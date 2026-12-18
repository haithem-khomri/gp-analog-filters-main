"""Random-search baseline: purely random circuits, no selection, no variation.

For each seed, draw random circuit pairs until one meets the mask or the
budget is exhausted.  The default budget (20,000) equals the number of
fitness evaluations of one GP run (200 + 100 generations x 198 offspring).

Usage:  python random_search.py [--seeds 10] [--budget 20000]
"""
import argparse
import random
import statistics

from gpfilter import config
from gpfilter.fitness import evaluate_circuit
from gpfilter.tree import random_tree, size


def search(seed, budget):
    """Return (evaluations needed, nodes of the circuit found), or (None, None)."""
    random.seed(seed)
    for evaluation in range(1, budget + 1):
        tree_a = random_tree(config.MAX_DEPTH)
        tree_b = random_tree(config.MAX_DEPTH)
        error, _ = evaluate_circuit(tree_a, tree_b)
        if error <= config.SUCCESS_THRESHOLD:
            return evaluation, size(tree_a) + size(tree_b)
    return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--mask", default=config.MASK_NAME, choices=sorted(config.MASKS))
    parser.add_argument("--budget", type=int, default=20000)
    args = parser.parse_args()
    config.MASK_NAME = args.mask

    found = []
    for seed in range(args.seeds):
        evaluations, n_nodes = search(seed, args.budget)
        status = f"success after {evaluations} evaluations, {n_nodes} nodes" \
            if evaluations else "failure"
        print(f"seed {seed}: {status}")
        if evaluations:
            found.append((evaluations, n_nodes))

    print(f"\nRandom search: {len(found)}/{args.seeds} successes "
          f"(budget {args.budget} evaluations per seed)")
    if found:
        print(f"  median evaluations to success: {statistics.median(e for e, _ in found):.0f}")
        print(f"  median nodes of the circuits found: {statistics.median(n for _, n in found):.0f}")


if __name__ == "__main__":
    main()
