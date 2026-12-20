#!/usr/bin/env python3
"""Compare a measured whisper bench JSON against a baseline JSON.

Gate rules:
  * Regression: actual metric > baseline * (1 + max_regression_pct/100) fails.
    Gated by default: batchMs and rtf (the Whisper benchmark performance).
    loadMs is reported as INFO because model loading varies with page cache /
    I/O (r4 observed ~5-10% drift); use --gate-load to gate it too.
  * Measurement health: run-to-run spread (batchSpreadPct or loadSpreadPct) >
    max_spread_pct on either side is a measurement failure and requires a
    re-run (exit non-zero).
  * Transcript: any fixture with text mismatch / failed golden comparison fails
    if the field is present in the actual JSON.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

DEFAULT_MAX_REGRESSION_PCT = 3.0
DEFAULT_MAX_SPREAD_PCT = 3.0


def spread_of(fixture):
    if fixture.get("batchSpreadPct") is not None:
        return float(fixture["batchSpreadPct"])
    samples = fixture.get("batchSamplesMs")
    if samples and len(samples) > 1:
        med = statistics.median(samples)
        if med:
            return (max(samples) - min(samples)) / med * 100.0
    return 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("actual", type=Path)
    ap.add_argument("--max-regression-pct", type=float, default=DEFAULT_MAX_REGRESSION_PCT)
    ap.add_argument("--max-spread-pct", type=float, default=DEFAULT_MAX_SPREAD_PCT)
    ap.add_argument("--json", action="store_true", help="also print machine-readable diff")
    ap.add_argument("--diff-out", type=Path, default=None, help="write machine-readable diff JSON")
    ap.add_argument("--gate-load", action="store_true", help="also gate loadMs at max_regression_pct")
    args = ap.parse_args()

    baseline = json.loads(args.baseline.read_text())
    actual = json.loads(args.actual.read_text())
    bfx = baseline.get("fixtures", {})
    afx = actual.get("fixtures", {})
    if not bfx or not afx:
        print("baseline or actual JSON has no fixtures", file=sys.stderr)
        return 2

    rows = []
    failures = []
    for name in sorted(afx):
        a = afx[name]
        b = bfx.get(name)
        if a.get("error"):
            failures.append(f"{name}: measurement error: {a['error']}")
            rows.append((name, "error", None, None, None, None, "FAIL"))
            continue
        if a.get("textMatch") == "mismatch" or a.get("passed") is False:
            failures.append(f"{name}: transcript/golden check failed")
        if b is None:
            rows.append((name, "unbaselined", None, None, None, None, "SKIP"))
            continue

        asp = spread_of(a)
        bsp = spread_of(b)
        alsp = float(a.get("loadSpreadPct", 0.0) or 0.0)
        blsp = float(b.get("loadSpreadPct", 0.0) or 0.0)
        if max(asp, alsp) > args.max_spread_pct:
            failures.append(f"{name}: actual spread batch {asp:.2f}% / load {alsp:.2f}% > {args.max_spread_pct:.1f}% (remeasure)")
        if max(bsp, blsp) > args.max_spread_pct:
            failures.append(f"{name}: baseline spread batch {bsp:.2f}% / load {blsp:.2f}% > {args.max_spread_pct:.1f}% (remeasure)")

        for metric in ("loadMs", "batchMs", "rtf"):
            bv = b.get(metric)
            av = a.get(metric)
            if bv is None or av is None:
                continue
            delta = (av - bv) / bv * 100.0 if bv else 0.0
            gated = metric != "loadMs" or args.gate_load
            regress = gated and delta > args.max_regression_pct
            if regress:
                failures.append(f"{name} {metric}: {av:.3f} vs {bv:.3f} ({delta:+.2f}% > {args.max_regression_pct:.1f}%)")
            status = "REGRESS" if regress else ("PASS" if gated else "INFO")
            rows.append((name, metric, bv, av, delta, (bsp, asp), status))

    print(f"{'fixture':<20} {'metric':<8} {'baseline':>12} {'actual':>12} {'delta%':>9} {'spread b/a%':>15}  status")
    print("-" * 90)
    for name, metric, bv, av, delta, spread, status in rows:
        if bv is None:
            print(f"{name:<20} {metric:<8} {'-':>12} {'-':>12} {'-':>9} {'-':>15}  {status}")
            continue
        sp = f"{spread[0]:.2f}/{spread[1]:.2f}" if spread else "-"
        print(f"{name:<20} {metric:<8} {bv:>12.3f} {av:>12.3f} {delta:>+8.2f}% {sp:>15}  {status}")

    # Additional informational metrics.
    for name in sorted(set(afx) & set(bfx)):
        a, b = afx[name], bfx[name]
        if a.get("rtf") is not None and b.get("rtf") is not None:
            print(f"  {name}: RTF {b['rtf']:.3f} -> {a['rtf']:.3f}; text {a.get('textMatch', 'n/a')}")

    result = {
        "ok": not failures,
        "failures": failures,
        "maxRegressionPct": args.max_regression_pct,
        "maxSpreadPct": args.max_spread_pct,
        "rows": [
            {"fixture": r[0], "metric": r[1], "baseline": r[2], "actual": r[3],
             "deltaPct": r[4], "status": r[6]}
            for r in rows
        ],
    }
    if args.diff_out:
        args.diff_out.parent.mkdir(parents=True, exist_ok=True)
        args.diff_out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    if failures:
        print("\nFAIL:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nPASS: no regression > %.1f%% and all spreads <= %.1f%%" % (
        args.max_regression_pct, args.max_spread_pct))
    return 0


if __name__ == "__main__":
    sys.exit(main())
