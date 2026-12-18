"""Statistics and figures from results/experiments.csv.

The Mann-Whitney and Fisher tests are computed here, so the script does not
import SciPy (that import hangs on some Windows installs).

Comparisons are made against the first configuration (the reference):
  * Mann-Whitney U test on the node counts (two-sided), raw and Bonferroni-corrected;
  * Vargha-Delaney A12 = Pr[reference has more nodes than the configuration]
    (A12 < 0.5: the configuration yields larger circuits);
  * Fisher's exact test on the success counts.

Usage:  python analyse_results.py [--no-show]
"""
import argparse
import csv
import math
import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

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


def _rankdata(values):
    """Average ranks, 1-based, stable on ties."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start
        while stop + 1 < len(values) and values[order[stop + 1]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop + 1]] = (start + stop) / 2 + 1
        start = stop + 1
    return ranks


def _norm_sf(z):
    """Upper tail of the standard normal, 1 - Phi(z)."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def mannwhitneyu_pvalue(reference, other):
    """Two-sided Mann-Whitney p-value with the usual continuity correction.

    This is the asymptotic test SciPy uses once both samples have more than
    a handful of observations. NaN when every value is identical.
    """
    reference = np.asarray(reference, dtype=float)
    other = np.asarray(other, dtype=float)
    if len(set(reference.tolist()) | set(other.tolist())) == 1:
        return float("nan")
    n1, n2 = len(reference), len(other)
    ranks = _rankdata(np.concatenate([reference, other]))
    u = float(ranks[:n1].sum() - n1 * (n1 + 1) / 2)
    mu = n1 * n2 / 2
    counts = Counter(np.concatenate([reference, other]).tolist())
    tie = sum(count ** 3 - count for count in counts.values())
    n = n1 + n2
    variance = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1)))
    if variance <= 0:
        return float("nan")
    z = 0.0 if u == mu else (u - mu - math.copysign(0.5, u - mu)) / math.sqrt(variance)
    return float(min(1.0, 2 * _norm_sf(abs(z))))


def fisher_exact_pvalue(table):
    """Two-sided Fisher exact p-value of a 2 by 2 table of counts."""
    a, b = int(table[0][0]), int(table[0][1])
    c, d = int(table[1][0]), int(table[1][1])
    row1, row2, col1 = a + b, c + d, a + c
    total = row1 + row2
    low, high = max(0, col1 - row2), min(col1, row1)

    def probability(k):
        return (math.comb(row1, k) * math.comb(row2, col1 - k)
                / math.comb(total, col1))

    observed = probability(a)
    total_p = sum(probability(k) for k in range(low, high + 1)
                  if probability(k) <= observed * (1 + 1e-8))
    return float(min(1.0, total_p))


def mann_whitney_p(reference, other):
    """Two-sided p-value, or NaN when all values are identical (test undefined)."""
    return mannwhitneyu_pvalue(reference, other)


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
        p_success = fisher_exact_pvalue(table)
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
    if ax.get_legend_handles_labels()[0]:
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
