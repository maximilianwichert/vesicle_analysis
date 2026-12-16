#!/usr/bin/env python3
"""Compare vesicle_sizer measurements against the synthetic ground truth.

    python compare_to_truth.py crops/truth.csv out/measurements.csv
"""
import csv
import sys

import numpy as np


def main(truth_csv, meas_csv):
    truth = {(r["group"], r["image"]): float(r["true_diameter_nm"])
             for r in csv.DictReader(open(truth_csv))}
    errs, n_missing = [], 0
    print(f"{'image':16s} {'true':>7s} {'measured':>9s} {'error':>8s}")
    for r in csv.DictReader(open(meas_csv)):
        key = (r["group"], r["image"])
        if key not in truth or not r.get("diameter_nm"):
            n_missing += 1
            continue
        t, m = truth[key], float(r["diameter_nm"])
        errs.append(m - t)
        print(f"{r['image']:16s} {t:7.1f} {m:9.2f} {m - t:+8.2f}")
    if not errs:
        sys.exit("no measurements matched the truth table")
    e = np.array(errs)
    print(f"\nn = {len(e)}" + (f" ({n_missing} not measured)" if n_missing else ""))
    print(f"mean bias  {e.mean():+.3f} nm")
    print(f"RMS error  {np.sqrt((e ** 2).mean()):.3f} nm")
    print(f"max |error| {np.abs(e).max():.3f} nm")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
