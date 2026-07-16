# -*- coding: utf-8 -*-
"""
run_pann_eval.py - Run PANN-FAD/IS/KLD for all conditions via av-benchmark.

Runs evaluate.py for each mode (off, cosine, signed_gram) and prints
a comparison table with numbers directly comparable to the FoleyBench paper.

FoleyBench SOTA reference:
  MMAudio:    FAD=8.76,  IS=11.2, KLD=2.43
  Diff-Foley: FAD=31.9,  IS=9.26, KLD=3.88
"""

import multiprocessing
multiprocessing.freeze_support()

import subprocess
import sys
import json
import csv
from pathlib import Path

ROOT     = Path(__file__).resolve().parent
PY       = str(ROOT / "difffoley-env" / "Scripts" / "python.exe")
AVBENCH  = ROOT / "av-benchmark"
EVAL_PY  = AVBENCH / "evaluate.py"
GT_DIR   = ROOT / "av_eval" / "gt"
AV_EVAL  = ROOT / "av_eval"

MODES = ["off", "cosine", "signed_gram"]


def run_eval(mode: str) -> dict:
    pred_dir  = AV_EVAL / f"pred_{mode}"
    cache_gt  = AV_EVAL / "cache_gt"
    cache_pred = AV_EVAL / f"cache_{mode}"

    cmd = [
        PY, str(EVAL_PY),
        "--gt_audio",     str(GT_DIR),
        "--gt_cache",     str(cache_gt),
        "--pred_audio",   str(pred_dir),
        "--pred_cache",   str(cache_pred),
        "--audio_length", "8",
        "--skip_video_related",
        "--skip_clap",
    ]
    print(f"\n[{mode}] Running evaluation...")
    r = subprocess.run(cmd, capture_output=True, text=True,
                       cwd=str(AVBENCH))
    print(r.stdout[-1000:] if r.stdout else "(no stdout)")
    if r.returncode != 0:
        print(f"  STDERR: {r.stderr[-500:]}")
    return {"mode": mode, "stdout": r.stdout, "stderr": r.stderr,
            "returncode": r.returncode}


def parse_metric(stdout: str, key: str) -> float:
    """Extract metric value from av-benchmark stdout."""
    for line in stdout.splitlines():
        line_lower = line.lower()
        if key.lower() in line_lower:
            parts = line.split()
            for p in parts:
                try:
                    return float(p)
                except ValueError:
                    pass
    return float("nan")


def main():
    results = []
    for mode in MODES:
        r = run_eval(mode)
        fad = parse_metric(r["stdout"], "FD_PANNs")
        isc = parse_metric(r["stdout"], "IS_PANNs")
        kld = parse_metric(r["stdout"], "KL_PANNs")
        results.append({"mode": mode, "FAD": fad, "IS": isc, "KLD": kld,
                         "stdout": r["stdout"]})

    # Print comparison table
    print("\n" + "=" * 65)
    print("PANN-FAD RESULTS  (directly comparable to FoleyBench paper)")
    print("=" * 65)
    print(f"{'Condition':<25} {'FAD (PANN)':>12} {'IS (PANN)':>10} {'KLD':>8}")
    print(f"{'--- SOTA REFERENCE ---':<25} {'':>12}")
    print(f"  {'MMAudio (paper)':<23} {'8.76':>12} {'11.2':>10} {'2.43':>8}")
    print(f"  {'Diff-Foley (paper)':<23} {'31.9':>12} {'9.26':>10} {'3.88':>8}")
    print("-" * 65)
    print(f"  {'--- OUR RESULTS ---'}")
    for r in results:
        print(f"  {r['mode']:<23} {r['FAD']:>12.2f} {r['IS']:>10.2f} {r['KLD']:>8.2f}")
    print("=" * 65)

    # Save CSV
    out = ROOT / "av_eval" / "pann_results.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "FAD", "IS", "KLD"])
        w.writeheader()
        for r in results:
            w.writerow({"mode": r["mode"], "FAD": r["FAD"],
                        "IS": r["IS"],     "KLD": r["KLD"]})
    print(f"\nSaved: {out}")

    valid = [r for r in results if r["FAD"] == r["FAD"]]
    if valid:
        best = min(valid, key=lambda x: x["FAD"])
        print(f"Best FAD: {best['mode']}  ({best['FAD']:.2f})")


if __name__ == "__main__":
    main()
