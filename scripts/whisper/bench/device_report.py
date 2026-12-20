#!/usr/bin/env python3
"""Parse raw whisper_bench_android output into the bench JSON schema.

Pure post-processing: no adb, no device access. Used by device.sh.
"""
import argparse
import hashlib
import json
import re
import statistics
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path

GOLDEN = {
    "sample_16k.wav": "Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years. 22,500 times longer than you.",
    "negation_trim.wav": "Do not send the payment today. No one should open the door. Ask not what your country can do for you.",
    "negation.wav": "Do not send the payment today. No one should open the door. Ask not what your country can do for you.",
    "jfk_trim.wav": "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.",
}

# Known tolerated punctuation variants (host emits a comma where devices/CPU
# golden use a period). Everything else must match character-for-character.
ALLOWED_VARIANTS = {
    "sample_16k.wav": [
        ("years, 22,500", "years. 22,500"),
    ],
}


def compare_text(fixture: str, text: str):
    golden = GOLDEN.get(fixture)
    if golden is None:
        return None, "unchecked", text
    if text == golden:
        return golden, "exact", text
    normalized = text
    for old, new in ALLOWED_VARIANTS.get(fixture, []):
        normalized = normalized.replace(old, new)
    if normalized == golden:
        return golden, "punctuation_variant", normalized
    return golden, "mismatch", normalized


def sha256_file(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wav_duration_s(path: Path):
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return None


def parse_json_lines(raw: str):
    entries = []
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def parse_perf(raw: str):
    """Aggregate `GGML_VK_PERF_LOGGER=1` Vulkan Timings blocks."""
    graph_totals_us = []
    ops = {}
    in_block = False
    num = r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    total_re = re.compile(r"^Total time:\s*(" + num + r")\s*us\.?$")
    op_re = re.compile(r"^(.*?):\s+(\d+)\s+x\s+(" + num + r")\s+us")
    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("Vulkan Timings:"):
            in_block = True
            continue
        if not in_block:
            continue
        m = total_re.match(s)
        if m:
            graph_totals_us.append(float(m.group(1)))
            in_block = False
            continue
        m = op_re.match(s)
        if m:
            key = m.group(1).strip()
            count = int(m.group(2))
            avg_us = float(m.group(3))
            rec = ops.setdefault(key, {"count": 0, "totalUs": 0.0})
            rec["count"] += count
            rec["totalUs"] += count * avg_us
    if not graph_totals_us:
        return None
    ops_out = {}
    for k, v in sorted(ops.items(), key=lambda kv: -kv[1]["totalUs"]):
        ops_out[k] = {
            "count": v["count"],
            "totalMs": round(v["totalUs"] / 1000.0, 3),
            "avgUs": round(v["totalUs"] / v["count"], 3) if v["count"] else 0.0,
        }
    return {
        "graphCount": len(graph_totals_us),
        "graphTotalMs": round(sum(graph_totals_us) / 1000.0, 3),
        "graphTotalMsMedian": round(statistics.median(graph_totals_us) / 1000.0, 3),
        "graphTotalsMs": [round(x / 1000.0, 3) for x in graph_totals_us],
        "ops": ops_out,
    }


def spread_pct(samples):
    vals = [x for x in samples if x is not None]
    if len(vals) < 2:
        return 0.0
    med = statistics.median(vals)
    if med == 0:
        return 0.0
    return round((max(vals) - min(vals)) / med * 100.0, 3)


def parse_fixture(fixture: str, runs_dir: Path, repeats: int, runs: int,
                  perf_logger: bool, fixture_path: Path, audio_s: float):
    load_samples = []
    batch_samples = []
    texts = []
    runtimes = []
    perf_runs = []
    errors = []
    for run_idx in range(runs):
        raw_path = runs_dir / f"{fixture}.run{run_idx + 1}.log"
        if not raw_path.exists():
            errors.append(f"missing raw log {raw_path}")
            continue
        raw = raw_path.read_text(errors="replace")
        entries = parse_json_lines(raw)
        load_entry = next((e for e in entries if "loadMs" in e), None)
        batch_entries = [e for e in entries if "batchMs" in e]
        if load_entry is None:
            errors.append(f"{raw_path.name}: no loadMs line")
        else:
            load_samples.append(float(load_entry["loadMs"]))
            if "runtime" in load_entry:
                runtimes.append(load_entry["runtime"])
        if len(batch_entries) != repeats:
            errors.append(f"{raw_path.name}: expected {repeats} batchMs lines, got {len(batch_entries)}")
        for e in batch_entries:
            batch_samples.append(float(e["batchMs"]))
            result = e.get("result")
            text = result.get("text") if isinstance(result, dict) else result
            if isinstance(text, str):
                texts.append(text)
        if perf_logger:
            perf = parse_perf(raw)
            if perf is None:
                errors.append(f"{raw_path.name}: no Vulkan Timings block")
            else:
                perf_runs.append(perf)

    if not batch_samples or not load_samples:
        return {
            "fixture": fixture,
            "sha256": sha256_file(fixture_path) if fixture_path.exists() else None,
            "audioDurationS": audio_s,
            "error": "; ".join(errors) or "no data",
        }

    # Text choice: if repeats disagree, flag it explicitly.
    unique_texts = list(dict.fromkeys(texts))
    chosen_text = unique_texts[0] if unique_texts else ""
    text_consistent = len(unique_texts) <= 1
    golden, match_kind, normalized = compare_text(fixture, chosen_text)
    if match_kind == "mismatch":
        errors.append(f"text mismatch vs golden (got: {chosen_text!r})")
    if not text_consistent:
        errors.append(f"repeat transcripts disagree: {unique_texts!r}")
    if match_kind == "unchecked":
        errors.append("no golden transcript for fixture")

    batch_med = statistics.median(batch_samples)
    load_med = statistics.median(load_samples)
    rtf = (batch_med / (audio_s * 1000.0)) if audio_s else None
    result = {
        "fixture": fixture,
        "sha256": sha256_file(fixture_path) if fixture_path.exists() else None,
        "audioDurationS": round(audio_s, 6) if audio_s else None,
        "runtime": runtimes[0] if runtimes else None,
        "loadMs": round(load_med, 2),
        "loadSamplesMs": [round(x, 2) for x in load_samples],
        "loadSpreadPct": spread_pct(load_samples),
        "batchMs": round(batch_med, 2),
        "batchSamplesMs": [round(x, 2) for x in batch_samples],
        "batchSpreadPct": spread_pct(batch_samples),
        "rtf": round(rtf, 3) if rtf is not None else None,
        "text": chosen_text,
        "textSha256": hashlib.sha256(chosen_text.encode("utf-8")).hexdigest(),
        "golden": golden,
        "textMatch": match_kind,
        "textConsistent": text_consistent,
        "passed": not errors,
    }
    if errors:
        result["error"] = "; ".join(errors)
    if perf_runs:
        # Merge op totals across runs; keep per-run graph totals for reference.
        merged_ops = {}
        for pr in perf_runs:
            for k, v in pr["ops"].items():
                rec = merged_ops.setdefault(k, {"count": 0, "totalMs": 0.0, "totalUs": 0.0})
                rec["count"] += v["count"]
                rec["totalUs"] += v["totalMs"] * 1000.0
                rec["totalMs"] += v["totalMs"]
        ops = {}
        for k, v in sorted(merged_ops.items(), key=lambda kv: -kv[1]["totalMs"]):
            ops[k] = {
                "count": v["count"],
                "totalMs": round(v["totalMs"], 3),
                "avgUs": round(v["totalUs"] / v["count"], 3) if v["count"] else 0.0,
            }
        result["perf"] = {
            "graphCountPerRun": [pr["graphCount"] for pr in perf_runs],
            "graphTotalMsPerRun": [pr["graphTotalMs"] for pr in perf_runs],
            "graphs": [pr["graphTotalsMs"] for pr in perf_runs],
            "ops": ops,
        }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fixtures-dir", type=Path, required=True)
    ap.add_argument("--fixtures", nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--perf-logger", action="store_true")
    ap.add_argument("--kind", default="device")
    ap.add_argument("--device", default=None)
    ap.add_argument("--runtime-dir", default=None)
    ap.add_argument("--bench-bin", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-sha256", required=True)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--command", default=None)
    ap.add_argument("--extra-json", type=Path, default=None)
    ap.add_argument("--dso-sha256", default=None)
    ap.add_argument("--bench-sha256", default=None)
    ap.add_argument("--libcxx-sha256", default=None)
    args = ap.parse_args()

    model_path = Path(args.model)
    model_sha = sha256_file(model_path) if model_path.exists() else None
    if model_sha and model_sha != args.model_sha256:
        print(f"model sha256 mismatch: local {model_sha} != expected {args.model_sha256}", file=sys.stderr)
        return 2

    fixtures = {}
    failed = False
    for fixture in args.fixtures:
        fp = args.fixtures_dir / fixture
        if not fp.exists():
            print(f"missing fixture: {fp}", file=sys.stderr)
            return 2
        audio_s = wav_duration_s(fp)
        info = parse_fixture(fixture, args.runs_dir, args.repeats, args.runs,
                             args.perf_logger, fp, audio_s)
        fixtures[fixture] = info
        if not info.get("passed", False):
            failed = True

    doc = {
        "schema": "hearth-whisper-bench-v1",
        "kind": args.kind,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": args.commit,
        "command": args.command,
        "device": args.device,
        "runtimeDir": args.runtime_dir,
        "benchBin": args.bench_bin,
        "sha256": {
            "dso": args.dso_sha256,
            "bench": args.bench_sha256,
            "libcxx": args.libcxx_sha256,
            "model": args.model_sha256,
        },
        "model": {"path": str(args.model), "sha256": args.model_sha256},
        "repeats": args.repeats,
        "runs": args.runs,
        "perfLogger": args.perf_logger,
        "fixtures": fixtures,
    }
    if args.extra_json and args.extra_json.exists():
        extra = json.loads(args.extra_json.read_text())
        for k, v in extra.items():
            doc.setdefault(k, v)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {args.out} ({len(fixtures)} fixtures, {'PASS' if not failed else 'FAIL'})")
    if failed:
        for name, info in fixtures.items():
            if not info.get("passed", False):
                print(f"  {name}: {info.get('error', 'failed')}", file=sys.stderr)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
