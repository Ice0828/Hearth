#!/usr/bin/env python3
"""Aggregate raw cl_bench result lines into medians + summary JSON."""
import json, pathlib, re, sys, statistics

def parse_results(path):
    out = []
    for line in path.read_text(errors="replace").splitlines():
        m = re.search(r'RESULT (\{.*\})', line)
        if m:
            try:
                out.append(json.loads(m.group(1)))
            except Exception:
                pass
    return out

def median(vals):
    return statistics.median(vals) if vals else None

def summarize_gemm(raw_dir, name_prefix, runs=3):
    runs_data = []
    for i in range(1, runs + 1):
        p = raw_dir / f"{name_prefix}-{i}.log"
        rs = parse_results(p)
        if not rs:
            print(f"WARN: no RESULT in {p}", file=sys.stderr)
            continue
        runs_data.append(rs[0])
    if not runs_data:
        return None
    base = dict(runs_data[0])
    for k in ("error",):
        base.pop(k, None)
    med = {
        "variant": base.get("variant"),
        "m": base.get("m"), "n": base.get("n"), "k": base.get("k"),
        "wg": base.get("wg"), "max_wg": base.get("max_wg"), "local_mem": base.get("local_mem"),
        "flops": base.get("flops"),
        "compile_ms": median([r.get("compile_ms") for r in runs_data]),
        "median_ms": median([r.get("median_ms") for r in runs_data]),
        "gflops": median([r.get("gflops") for r in runs_data]),
        "runs_ms": [r.get("median_ms") for r in runs_data],
        "runs_gflops": [r.get("gflops") for r in runs_data],
        "spread_pct": (max(r["median_ms"] for r in runs_data) - min(r["median_ms"] for r in runs_data)) / median([r["median_ms"] for r in runs_data]) * 100.0 if len(runs_data) > 1 else 0.0,
    }
    return med

def summarize_fa(raw_dir, tag, runs=3):
    runs_data = []
    for i in range(1, runs + 1):
        p = raw_dir / f"fa-{tag}-{i}.log"
        rs = parse_results(p)
        if not rs:
            print(f"WARN: no RESULT in {p}", file=sys.stderr)
            continue
        runs_data.append(rs[0])
    if not runs_data:
        return None
    base = runs_data[0]
    return {
        "variant": base.get("variant"), "block_n": base.get("block_n"),
        "nq": base.get("nq"), "nkv": base.get("nkv"), "head": base.get("head"),
        "max_wg": base.get("max_wg"), "local_mem": base.get("local_mem"),
        "flops": base.get("flops"),
        "compile_ms": median([r.get("compile_ms") for r in runs_data]),
        "median_ms": median([r.get("median_ms") for r in runs_data]),
        "gflops": median([r.get("gflops") for r in runs_data]),
        "runs_ms": [r.get("median_ms") for r in runs_data],
        "runs_gflops": [r.get("gflops") for r in runs_data],
        "spread_pct": (max(r["median_ms"] for r in runs_data) - min(r["median_ms"] for r in runs_data)) / median([r["median_ms"] for r in runs_data]) * 100.0 if len(runs_data) > 1 else 0.0,
    }

def main():
    raw_dir = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2])
    summary = {"gemm_tuning_shapeA": {}, "gemm_v15": {}, "fa_v1": {}}
    for v in ("v1", "v5", "v8", "v11", "v14"):
        s = summarize_gemm(raw_dir, f"gemm-{v}-A")
        if s: summary["gemm_tuning_shapeA"][v] = s
    for tag in ("A", "B", "C"):
        s = summarize_gemm(raw_dir, f"gemm-v15-{tag}")
        if s: summary["gemm_v15"][tag] = s
    for tag in ("self1500", "cross448", "self448"):
        s = summarize_fa(raw_dir, tag)
        if s: summary["fa_v1"][tag] = s
    # validation logs
    res_dir = raw_dir.parent
    val = {}
    for p in sorted(res_dir.glob("validate-*.log")):
        for line in p.read_text().splitlines():
            if line.startswith("JSON "):
                val[p.stem] = json.loads(line[5:])
    summary["validation"] = val
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
