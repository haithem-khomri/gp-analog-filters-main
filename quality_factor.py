"""Quality factor Q and frequencies of the four-node circuits found by GP.

Reads results/experiments.csv, keeps the successful runs (or all runs with --include-failed) whose final
circuit has four nodes, recognises the two second-order structures and computes Q
analytically from the evolved component values (see gpfilter/quality.py).

Usage:  python quality_factor.py [--csv results/experiments.csv]
"""
import argparse
import csv
import statistics

from gpfilter.quality import (BUTTERWORTH_Q, minus_3db_frequency,
                              natural_frequency, quality_factor,
                              second_order_parameters)
from gpfilter.tree import from_text

F0_WINDOW = (701.0, 889.0)      # Butterworth window for the low-pass mask of the paper


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--csv", default="results/experiments.csv")
    parser.add_argument("--include-failed", action="store_true",
                        help="also use final 4-node circuits of runs that did not reach zero error")
    args = parser.parse_args()

    with open(args.csv, encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file)
                if int(r["n_nodes"]) == 4 and (args.include_failed or int(r["success"]) == 1)]

    topologies, q_values, f0_values, f3db_values, unrecognised = [], [], [], [], 0
    for row in rows:
        parameters = second_order_parameters(from_text(row["circuit_A"]),
                                             from_text(row["circuit_B"]))
        if parameters is None:
            unrecognised += 1
            continue
        topology, r, l, c = parameters
        q = quality_factor(topology, r, l, c)
        f0 = natural_frequency(l, c)
        topologies.append(topology)
        q_values.append(q)
        f0_values.append(f0)
        f3db_values.append(minus_3db_frequency(q, f0))

    n = len(q_values)
    print(f"Runs with a 4-node final circuit: {len(rows)} "
          f"(recognised: {n}, unrecognised: {unrecognised})")
    print(f"  topology 1 (A=L, B=R//C): {topologies.count(1)}")
    print(f"  topology 2 (A=R+L, B=C) : {topologies.count(2)}")
    close = sum(abs(q - BUTTERWORTH_Q) < 0.10 for q in q_values)
    print(f"\nQ  (Butterworth = {BUTTERWORTH_Q:.3f}): median {statistics.median(q_values):.3f}, "
          f"min {min(q_values):.3f}, max {max(q_values):.3f}")
    print(f"   |Q - 0.707| < 0.10: {close}/{n}")
    inside = sum(F0_WINDOW[0] <= f <= F0_WINDOW[1] for f in f0_values)
    print(f"f0 (natural frequency): median {statistics.median(f0_values):.0f} Hz, "
          f"inside {F0_WINDOW[0]:.0f}-{F0_WINDOW[1]:.0f} Hz: {inside}/{n}")
    print(f"-3 dB frequency       : median {statistics.median(f3db_values):.0f} Hz "
          f"(equals f0 only when Q = 0.707)")


if __name__ == "__main__":
    main()
