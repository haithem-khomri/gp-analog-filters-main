"""Statistics and figures from results/experiments.csv.

Comparisons are made against the first configuration (the reference):
  * Mann-Whitney U test on the node counts (two-sided), raw and Bonferroni-corrected;
  * Vargha-Delaney A12 = Pr[reference has more nodes than the configuration]
    (A12 < 0.5: the configuration yields larger circuits);
  * Fisher's exact test on the success counts.

Usage:  python analyse_results.py [--no-show]
"""
import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

FOLDER = "results"            # overridden by --folder


def read_results():
    with open(f"{FOLDER}/experiments.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    names = list(dict.fromkeys(r["config"] for r in rows))
    data = {}
    for name in names:
        subset = [r for r in rows if r["config"] == name]
        data[name] = {
            "success": np.array([int(r["success"]) for r in subset]),
            "error": np.array([float(r["final_error"]) for r in subset]),
            "nodes": np.array([float(r["n_nodes"]) for r in subset]),
            "first_gen": np.array([float(r["first_success_generation"]) for r in subset
                                   if r["first_success_generation"] not in ("", "None")]),
            "ranked_gen": np.array([float(r["best_ranked_success_generation"]) for r in subset
                                    if r["best_ranked_success_generation"] not in ("", "None")]),
            "first_evals": np.array([float(r["first_success_evaluations"]) for r in subset
                                     if r["first_success_evaluations"] not in ("", "None")]),
        }
    return names, data


def a12(reference, other):
    """Pr[reference > other] + 0.5 Pr[reference == other]."""
    reference, other = np.asarray(reference), np.asarray(other)
    return float((reference[:, None] > other[None, :]).mean()
                 + 0.5 * (reference[:, None] == other[None, :]).mean())


def mann_whitney_p(reference, other):
    """Two-sided p-value, or NaN when all values are identical (test undefined)."""
    if len(set(reference) | set(other)) == 1:
        return float("nan")
    return float(mannwhitneyu(reference, other, alternative="two-sided").pvalue)


def print_tables(names, data):
    print("med.gen = first generation with ANY perfect circuit; "
          "med.gen* = first generation whose best-RANKED circuit is perfect")
    print(f"{'config':11s} {'success':>8s} {'med.err':>8s} {'med.nodes':>10s} "
          f"{'med.gen':>8s} {'med.gen*':>9s} {'med.evals':>10s}")
    for name in names:
        d = data[name]
        print(f"{name:11s} {d['success'].sum():5d}/{len(d['success']):<2d} "
              f"{np.median(d['error']):8.2f} {np.median(d['nodes']):10.1f} "
              f"{np.median(d['first_gen']) if len(d['first_gen']) else float('nan'):8.1f} "
              f"{np.median(d['ranked_gen']) if len(d['ranked_gen']) else float('nan'):9.1f} "
              f"{np.median(d['first_evals']) if len(d['first_evals']) else float('nan'):10.0f}")

    reference, others = names[0], names[1:]
    n_tests = len(others)
    print(f"\nTests against {reference} (Bonferroni: p x {n_tests}, capped at 1)")
    print(f"{'config':11s} {'p raw':>8s} {'p Bonf.':>8s} {'A12':>6s} {'p succ.':>8s}")
    lines = []
    for name in others:
        raw = mann_whitney_p(data[reference]["nodes"], data[name]["nodes"])
        corrected = min(1.0, raw * n_tests)
        effect = a12(data[reference]["nodes"], data[name]["nodes"])
        table = [[data[reference]["success"].sum(), (1 - data[reference]["success"]).sum()],
                 [data[name]["success"].sum(), (1 - data[name]["success"]).sum()]]
        p_success = float(fisher_exact(table)[1])
        print(f"{name:11s} {raw:8.4f} {corrected:8.4f} {effect:6.2f} {p_success:8.4f}")
        lines.append((name, raw, corrected, effect, p_success))
    with open(f"{FOLDER}/statistical_tests.csv", "w", encoding="utf-8") as file:
        file.write("config,p_nodes_raw,p_nodes_bonferroni,A12_nodes,p_success_fisher\n")
        for name, raw, corrected, effect, p_success in lines:
            file.write(f"{name},{raw:.5f},{corrected:.5f},{effect:.3f},{p_success:.5f}\n")


def make_figures(names, data):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].boxplot([data[n]["error"] for n in names])
    axes[0].set_yscale("symlog", linthresh=0.1)
    axes[0].set_ylabel("Final mask error (dB, symlog)")
    axes[0].set_title("Filter quality")
    axes[1].boxplot([data[n]["nodes"] for n in names])
    axes[1].set_ylabel("Number of nodes")
    axes[1].set_title("Circuit size")
    for ax in axes:
        ax.set_xticklabels(names, rotation=30)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FOLDER}/fig_boxplots.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(names, [100 * data[n]["success"].mean() for n in names], color="#4C78A8")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Runs whose final circuit has zero mask error")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FOLDER}/fig_success.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 5))
    for name in names:
        path = f"{FOLDER}/curves_{name}.npy"
        if os.path.exists(path):
            curves = np.load(path)
            generations = np.arange(curves.shape[1])
            ax.plot(generations, np.median(curves, axis=0), linewidth=2, label=name)
            ax.fill_between(generations, np.percentile(curves, 25, axis=0),
                            np.percentile(curves, 75, axis=0), alpha=0.12)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Mask error of the best individual (symlog)")
    ax.set_title("Convergence: median and quartiles over seeds")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FOLDER}/fig_convergence.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    rng = np.random.default_rng(0)
    for name in names:
        d = data[name]
        ax.scatter(d["nodes"] + rng.uniform(-0.25, 0.25, len(d["nodes"])), d["error"],
                   alpha=0.65, label=name)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlabel("Number of nodes (small horizontal jitter)")
    ax.set_ylabel("Final mask error (dB, symlog)")
    ax.set_title("Error / complexity trade-off")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FOLDER}/fig_tradeoff.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", default="results", help="folder holding experiments.csv")
    parser.add_argument("--no-show", action="store_true", help="save figures only")
    args = parser.parse_args()
    global FOLDER
    FOLDER = args.folder
    if args.no_show:
        plt.switch_backend("Agg")

    names, data = read_results()
    print_tables(names, data)
    make_figures(names, data)
    print(f"\nFigures and statistical_tests.csv written to {FOLDER}/")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
