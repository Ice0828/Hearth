#!/usr/bin/env python3
"""L1 host microbenchmark (RTX 4060) for Whisper Vulkan.

Runs inside the RTX protocol wrapper (run_host_bench.sh):
  * end-to-end whisper_gpu_smoke on fixtures, before/after DSO via LD_LIBRARY_PATH
    with golden transcript verification and batch timing
  * single-op Q5_0 matmul kernel check against the CPU backend (cosine / L2)

Writes machine-readable JSON and exits non-zero on any tolerance/text failure.
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
REPO = BENCH_DIR.parent.parent.parent
sys.path.insert(0, str(BENCH_DIR))
from device_report import compare_text, sha256_file  # noqa: E402

DEFAULT_MODEL = "/home/cww/Downloads/ggml-medium-q5_0.bin"
DEFAULT_MODEL_SHA = "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f"
DEFAULT_FIXTURE = "sample_16k.wav"
ALL_FIXTURES = ["sample_16k.wav", "negation_trim.wav", "negation.wav", "jfk_trim.wav"]


def resolve_fixtures_dir(explicit):
    if explicit:
        return Path(explicit)
    for cand in [
        REPO / "build/whisper-host-bench/fixtures",
        REPO.parent / "hearth-vulkan-2b/build/whisper-host-bench/fixtures",
    ]:
        if cand.is_dir():
            return cand
    return REPO / "build/whisper-host-bench/fixtures"


def parse_smoke_output(raw):
    entries = []
    for line in raw.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            entries.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    load = [e for e in entries if "loadMs" in e]
    batches = [e for e in entries if "batchMs" in e]
    final = [e for e in entries if "streamFinal" in e]
    return load, batches, final


def extract_text(obj):
    if isinstance(obj, dict):
        return obj.get("text", "")
    return obj if isinstance(obj, str) else ""


def run_smoke(smoke_bin, model, model_sha, fixture_path, dso_dir, vk11, timeout):
    env = os.environ.copy()
    old = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = str(dso_dir) + (":" + old if old else "")
    if vk11:
        env["HEARTH_VK_FORCE_VK11"] = "1"
    proc = subprocess.run(
        [str(smoke_bin), str(model), model_sha, str(fixture_path), "vulkan"],
        env=env, capture_output=True, text=True, timeout=timeout,
    )
    return proc


def measure_role(fixtures, fixtures_dir, smoke_bin, model, model_sha, dso_dir,
                 host_runs, vk11, timeout):
    out = {}
    failures = []
    for fixture in fixtures:
        fixture_path = fixtures_dir / fixture
        load_samples = []
        batch_samples = []
        texts = []
        runtimes = []
        text_kinds = []
        for run_idx in range(host_runs):
            proc = run_smoke(smoke_bin, model, model_sha, fixture_path, dso_dir, vk11, timeout)
            if proc.returncode != 0:
                failures.append(f"{fixture}: smoke run {run_idx+1} rc={proc.returncode}: {proc.stderr[-400:]}")
                continue
            load, batches, final = parse_smoke_output(proc.stdout)
            if not load or len(batches) != 3 or len(final) != 1:
                failures.append(
                    f"{fixture}: unexpected smoke output (load={len(load)} batch={len(batches)} final={len(final)})")
                continue
            runtimes.append(load[0].get("runtime", ""))
            load_samples.append(float(load[0]["loadMs"]))
            batch_texts = [extract_text(b.get("result")) for b in batches]
            final_text = extract_text(final[0].get("streamFinal"))
            if len(set(batch_texts)) != 1:
                failures.append(f"{fixture}: repeated batch transcripts disagree: {batch_texts!r}")
            for b in batches:
                batch_samples.append(float(b["batchMs"]))
            for t in batch_texts + [final_text]:
                texts.append(t)
            golden, kind, _ = compare_text(fixture, batch_texts[0])
            if kind == "mismatch":
                failures.append(f"{fixture}: batch transcript mismatch (got {batch_texts[0]!r})")
            if kind == "unchecked":
                failures.append(f"{fixture}: no golden transcript for fixture")
            text_kinds.append(kind)
            _, stream_kind, _ = compare_text(fixture, final_text)
            if stream_kind == "mismatch":
                failures.append(f"{fixture}: streamFinal transcript mismatch (got {final_text!r})")
            text_kinds.append(stream_kind)
        if not batch_samples:
            out[fixture] = {"passed": False, "error": "no successful smoke run"}
            continue
        batch_med = statistics.median(batch_samples)
        load_med = statistics.median(load_samples)
        spread = ((max(batch_samples) - min(batch_samples)) / batch_med * 100.0) if len(batch_samples) > 1 else 0.0
        load_spread = ((max(load_samples) - min(load_samples)) / load_med * 100.0) if len(load_samples) > 1 else 0.0
        # Summarize text match: worst of recorded kinds.
        if "mismatch" in text_kinds:
            match_kind = "mismatch"
        elif "unchecked" in text_kinds:
            match_kind = "unchecked"
        elif "punctuation_variant" in text_kinds:
            match_kind = "punctuation_variant"
        else:
            match_kind = "exact"
        # Use median-sample text (most common text).
        chosen_text = max(set(texts), key=texts.count) if texts else ""
        golden, _, _ = compare_text(fixture, chosen_text)
        rec = {
            "fixture": fixture,
            "sha256": sha256_file(fixture_path),
            "runtime": runtimes[0] if runtimes else None,
            "loadMs": round(load_med, 2),
            "loadSamplesMs": [round(x, 2) for x in load_samples],
            "loadSpreadPct": round(load_spread, 3),
            "batchMs": round(batch_med, 2),
            "batchSamplesMs": [round(x, 2) for x in batch_samples],
            "batchSpreadPct": round(spread, 3),
            "rtf": None,
            "text": chosen_text,
            "textSha256": hashlib.sha256(chosen_text.encode("utf-8")).hexdigest(),
            "golden": golden,
            "textMatch": match_kind,
            "hostRuns": host_runs,
            "passed": match_kind in ("exact", "punctuation_variant") and not any(
                fixture in f for f in failures),
        }
        # Fill RTF from fixture audio duration.
        dur = None
        try:
            import wave
            with wave.open(str(fixture_path), "rb") as w:
                dur = w.getnframes() / float(w.getframerate())
        except Exception:
            pass
        if dur:
            rec["audioDurationS"] = round(dur, 6)
            rec["rtf"] = round(batch_med / (dur * 1000.0), 3)
        if not rec["passed"] and "error" not in rec:
            rec["error"] = "; ".join(f for f in failures if fixture in f)
        out[fixture] = rec
    return out, failures


def compile_kernel_check(kernel_src, build_dir, after_dir):
    build_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / "kernel_check"
    need_build = not exe.exists() or exe.stat().st_mtime < kernel_src.stat().st_mtime
    if need_build:
        include = REPO / "common-jni/src/main/cpp/whisper/upstream/ggml/include"
        cmd = [
            "g++", "-O2", "-std=c++17", f"-I{include}", str(kernel_src),
            f"-L{after_dir}", "-lhearth_whisper_vulkan", "-o", str(exe),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"failed to compile kernel_check:\n{proc.stderr}")
    return exe


def run_kernel_check(exe, dso_dir, vk11, timeout, out_path=None):
    env = os.environ.copy()
    old = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = str(dso_dir) + (":" + old if old else "")
    if vk11:
        env["HEARTH_VK_FORCE_VK11"] = "1"
    proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        return {"passed": False, "returncode": proc.returncode,
                "stdout": proc.stdout[-500:], "stderr": proc.stderr[-500:]}
    line = next((l for l in proc.stdout.splitlines() if l.strip().startswith("{")), None)
    if not line:
        return {"passed": False, "error": "no JSON line", "stdout": proc.stdout[-500:], "stderr": proc.stderr[-500:]}
    try:
        res = json.loads(line)
    except json.JSONDecodeError as e:
        return {"passed": False, "error": f"bad JSON: {e}", "stdout": proc.stdout[-500:]}
    res["passed"] = bool(res.get("passed", False))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--after-dir", default=str(REPO / "build/whisper-runtime/host"))
    ap.add_argument("--before-dir", default=None, help="baseline DSO directory for A/B timing")
    ap.add_argument("--smoke-bin", default=str(REPO / "build/whisper-runtime/host/whisper_gpu_smoke"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--model-sha256", default=DEFAULT_MODEL_SHA)
    ap.add_argument("--fixtures-dir", default=None)
    ap.add_argument("--fixtures", default=DEFAULT_FIXTURE,
                    help="comma-separated list or 'all' (default sample_16k.wav)")
    ap.add_argument("--host-runs", type=int, default=3)
    ap.add_argument("--vk11", action="store_true", help="set HEARTH_VK_FORCE_VK11=1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--timeout", type=int, default=180, help="per smoke/kernel run timeout seconds")
    args = ap.parse_args()

    if os.environ.get("HEARTH_HOST_BENCH_WRAPPED") != "1":
        print("ERROR: run via scripts/whisper/bench/host/run_host_bench.sh "
              "(it enforces the RTX lock + qwen4-strata stop/start protocol).", file=sys.stderr)
        return 2
    icd = os.environ.get("VK_ICD_FILENAMES", "")
    if "nvidia_icd.json" not in icd:
        print(f"ERROR: VK_ICD_FILENAMES must point to nvidia_icd.json, got {icd!r}", file=sys.stderr)
        return 2

    after_dir = Path(args.after_dir).resolve()
    before_dir = Path(args.before_dir).resolve() if args.before_dir else None
    smoke_bin = Path(args.smoke_bin).resolve()
    model = Path(args.model)
    fixtures_dir = resolve_fixtures_dir(args.fixtures_dir)
    fixtures = ALL_FIXTURES if args.fixtures == "all" else [x.strip() for x in args.fixtures.split(",") if x.strip()]
    if args.host_runs < 1:
        print("--host-runs must be >= 1", file=sys.stderr)
        return 2
    for p in [after_dir / "libhearth_whisper_vulkan.so", smoke_bin, model]:
        if not p.exists():
            print(f"ERROR: missing {p}", file=sys.stderr)
            return 2
    if before_dir and not (before_dir / "libhearth_whisper_vulkan.so").exists():
        print(f"ERROR: missing {before_dir / 'libhearth_whisper_vulkan.so'}", file=sys.stderr)
        return 2
    if sha256_file(model) != args.model_sha256:
        print("ERROR: model sha256 mismatch", file=sys.stderr)
        return 2

    failures = []
    kernel_src = HERE / "kernel_check.cpp"
    tools_dir = REPO / "build/whisper-bench-tools"
    exe = compile_kernel_check(kernel_src, tools_dir, after_dir)
    kernel_after = run_kernel_check(exe, after_dir, args.vk11, args.timeout)
    kernel = {"after": kernel_after}
    if before_dir:
        kernel["before"] = run_kernel_check(exe, before_dir, args.vk11, args.timeout)
    if not kernel_after.get("passed"):
        failures.append("kernel check failed against CPU reference")

    after_fx, f_after = measure_role(fixtures, fixtures_dir, smoke_bin, model, args.model_sha256,
                                     after_dir, args.host_runs, args.vk11, args.timeout)
    failures.extend(f_after)
    before_fx = None
    if before_dir:
        before_fx, f_before = measure_role(fixtures, fixtures_dir, smoke_bin, model, args.model_sha256,
                                           before_dir, args.host_runs, args.vk11, args.timeout)
        failures.extend(f"before: {x}" for x in f_before)

    # A/B delta (after vs before), positive delta = slower.
    ab = {}
    if before_fx:
        for fixture in fixtures:
            a = after_fx.get(fixture, {})
            b = before_fx.get(fixture, {})
            if "batchMs" in a and "batchMs" in b:
                ab[fixture] = {
                    "loadDeltaPct": round((a["loadMs"] - b["loadMs"]) / b["loadMs"] * 100.0, 2),
                    "batchDeltaPct": round((a["batchMs"] - b["batchMs"]) / b["batchMs"] * 100.0, 2),
                }

    doc = {
        "schema": "hearth-whisper-bench-v1",
        "kind": "host",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                 capture_output=True, text=True).stdout.strip() or None,
        "vk11": args.vk11,
        "hostRuns": args.host_runs,
        "model": {"path": str(model), "sha256": args.model_sha256},
        "dso": {
            "after": {"dir": str(after_dir), "sha256": sha256_file(after_dir / "libhearth_whisper_vulkan.so")},
            **({"before": {"dir": str(before_dir), "sha256": sha256_file(before_dir / "libhearth_whisper_vulkan.so")}}
               if before_dir else {}),
        },
        "smokeBin": {"path": str(smoke_bin), "sha256": sha256_file(smoke_bin)},
        "kernelCheck": kernel,
        "fixtures": after_fx,
        **({"beforeFixtures": before_fx, "abDeltaPct": ab} if before_fx else {}),
        "passed": not failures,
        "failures": failures,
    }
    out = Path(args.out) if args.out else (REPO / "build/whisper-bench-results" /
                                           f"host-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")

    print(f"kernel q5_0_mul_mat: cosine={kernel_after.get('cosine')} l2Rel={kernel_after.get('l2Rel')} "
          f"cpuMs={kernel_after.get('cpuMs')} gpuMs={kernel_after.get('gpuMs')} "
          f"passed={kernel_after.get('passed')}")
    for fixture in fixtures:
        a = after_fx.get(fixture, {})
        line = f"{fixture}: after loadMs={a.get('loadMs')} batchMs={a.get('batchMs')} text={a.get('textMatch')}"
        if before_fx:
            b = before_fx.get(fixture, {})
            line += f" | before batchMs={b.get('batchMs')} delta={ab.get(fixture, {}).get('batchDeltaPct')}%"
        print(line)
    print(f"result: {out} ({'PASS' if not failures else 'FAIL'})")
    for f in failures:
        print(f"  FAIL: {f}", file=sys.stderr)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
