"""Re-check every final circuit of results/experiments.csv on a dense grid.

The evolution only sees ~55 test frequencies; this script evaluates the mask
error on 5,000 log-spaced frequencies to detect overfitting to the test grid.

Usage:  python dense_check.py [--points 5000] [--csv results/experiments.csv]
"""
import argparse
import csv

import numpy as np

from gpfilter import config
from gpfilter.circuit import gain_curve
from gpfilter.fitness import mask_error
from gpfilter.tree import from_text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--points", type=int, default=5000)
    parser.add_argument("--mask", default=config.MASK_NAME, choices=sorted(config.MASKS))
    parser.add_argument("--csv", default="results/experiments.csv")
    args = parser.parse_args()
    config.MASK_NAME = args.mask

    f_dense = np.logspace(np.log10(config.F_MIN), np.log10(config.F_MAX), args.points)
    with open(args.csv, encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    per_config = {}
    for row in rows:
        tree_a, tree_b = from_text(row["circuit_A"]), from_text(row["circuit_B"])
        _, gain = gain_curve(tree_a, tree_b, f_dense)
        error = mask_error(f_dense, gain)
        category = ("perfect" if error <= config.SUCCESS_THRESHOLD
                    else "near-perfect" if error < 0.1 else "violation")
        per_config.setdefault(row["config"], []).append(category)

    total = {"perfect": 0, "near-perfect": 0, "violation": 0}
    print(f"Dense-grid check on {args.points} frequencies")
    for name, categories in per_config.items():
        counts = {c: categories.count(c) for c in total}
        for c in total:
            total[c] += counts[c]
        print(f"  {name:11s} perfect={counts['perfect']:2d}  "
              f"near-perfect={counts['near-perfect']}  violation={counts['violation']}")
    n = len(rows)
    print(f"\nAll {n} circuits: " + ", ".join(f"{c} {total[c]} ({100 * total[c] / n:.0f}%)"
                                              for c in total))


if __name__ == "__main__":
    main()
