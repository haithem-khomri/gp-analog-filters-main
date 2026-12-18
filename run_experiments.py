"""Run every configuration on several seeds and write results/experiments.csv.

Usage:  python run_experiments.py [--seeds 10] [--generations 100] [--mask lowpass]

Each run uses the same seeds across configurations and does not stop early.
"""
import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np

from gpfilter import config, evolution
from gpfilter.tree import to_text

# configuration name -> parameters of gpfilter/config.py that it changes
CONFIGS = {
    "RLC_p4":     {},                               # reference
    "RLC_p3":     {"MAX_DEPTH": 3},
    "RLC_p5":     {"MAX_DEPTH": 5},
    "RLC_pen0":   {"PENALTY_PER_NODE": 0.0},        # no complexity penalty
    "RLC_pen0.5": {"PENALTY_PER_NODE": 0.5},        # strong penalty
}

FIELDS = ["config", "seed", "success", "final_error", "n_nodes", "fitness",
          "first_success_generation", "first_success_evaluations",
          "best_ranked_success_generation", "n_evaluations", "time_s", "circuit_A", "circuit_B"]


def one_run(args):
    name, params, seed, n_generations, mask = args
    start = time.time()
    with config.override(MASK_NAME=mask, **params):
        history = evolution.run(seed=seed, n_generations=n_generations,
                                verbose=False, stop_on_success=False)
    best = history["best"]
    row = {"config": name, "seed": seed, "success": int(history["success"]),
           "final_error": best.error, "n_nodes": best.n_nodes,
           "fitness": best.fitness,
           "first_success_generation": history["first_success_generation"],
           "first_success_evaluations": history["first_success_evaluations"],
           "best_ranked_success_generation": history["best_ranked_success_generation"],
           "n_evaluations": history["n_evaluations"],
           "time_s": round(time.time() - start, 2),
           "circuit_A": to_text(best.tree_a, 8), "circuit_B": to_text(best.tree_b, 8)}
    return row, history["best_error"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--generations", type=int, default=config.N_GENERATIONS)
    parser.add_argument("--mask", default=config.MASK_NAME, choices=sorted(config.MASKS))
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tasks = [(name, params, seed, args.generations, args.mask)
             for name, params in CONFIGS.items() for seed in range(args.seeds)]
    print(f"{len(tasks)} runs ({len(CONFIGS)} configurations x {args.seeds} seeds)")

    rows, curves = [], {name: [] for name in CONFIGS}
    with Pool() as pool:
        for done, (row, curve) in enumerate(pool.imap_unordered(one_run, tasks), 1):
            rows.append(row)
            curves[row["config"]].append((row["seed"], curve))
            if done % 10 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} finished")

    order = list(CONFIGS)
    rows.sort(key=lambda r: (order.index(r["config"]), r["seed"]))
    with open(f"{args.out}/experiments.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for name, items in curves.items():
        np.save(f"{args.out}/curves_{name}.npy", np.array([c for _, c in sorted(items)]))
    print(f"Written: {args.out}/experiments.csv   (next: python analyse_results.py)")


if __name__ == "__main__":
    main()
