"""Run ONE evolution, save the best circuit and draw the figures.

Usage:  python run_evolution.py [--seed 42] [--generations 100] [--mask lowpass]
                                [--out results/single_run] [--no-show]
"""
import argparse

import matplotlib.pyplot as plt

from gpfilter import config, evolution, plotting, schematic
from gpfilter.tree import to_text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--generations", type=int, default=config.N_GENERATIONS)
    parser.add_argument("--mask", default=config.MASK_NAME, choices=sorted(config.MASKS))
    parser.add_argument("--out", default="results/single_run")
    parser.add_argument("--no-show", action="store_true", help="save figures only")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")

    with config.override(MASK_NAME=args.mask):
        history = evolution.run(seed=args.seed, n_generations=args.generations)
        best = history["best"]
        print(f"\nBest circuit: fitness {best.fitness:.3f} | error {best.error:.3f} "
              f"| nodes {best.n_nodes} | evaluations {history['n_evaluations']}")
        print(f"  A: {to_text(best.tree_a)}\n  B: {to_text(best.tree_b)}")

        evolution.save(history, args.out)
        plotting.save_run_figures(history, args.out)
        schematic.draw_circuit(best.tree_a, best.tree_b,
                               f"Best circuit (error {best.error:.2f}, {best.n_nodes} nodes)"
                               ).savefig(f"{args.out}/schematic.png", dpi=150)
        schematic.explanation_figure(best.tree_a, best.tree_b
                                     ).savefig(f"{args.out}/explanation.png", dpi=150)
    print(f"Results and figures written to {args.out}/")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
