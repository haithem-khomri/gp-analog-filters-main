"""Analytic reference for the VOICE BAND-PASS mask: second-order Butterworth.

(Earlier study; the paper's low-pass mask uses quality_factor.py instead.)

Classical design: a second-order low-pass prototype with a series inductor (A)
and a capacitor in parallel with the load R (B), transformed to a band-pass by
turning each inductor into a series LC and each capacitor into a parallel LC.
The result fits the two-tree topology of the project.

Usage:  python butterworth_reference.py [--no-show]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from gpfilter import config, plotting, schematic
from gpfilter.circuit import frequency_grid, gain_curve
from gpfilter.fitness import evaluate_circuit, mask_error, score
from gpfilter.tree import Node, is_valid, to_text

MARGIN = 1.08       # design band 8 % wider than the voice band


def design_band():
    low, high = config.mask()["passband"]
    return low / MARGIN, high * MARGIN


def ideal_gain(f, order):
    """Gain (dB) of an ideal Butterworth band-pass of the given order."""
    f_low, f_high = design_band()
    omega = (f ** 2 - f_low * f_high) / (f * (f_high - f_low))
    return -10 * np.log10(1 + omega ** (2 * order))


def minimal_order(max_order=10):
    f = frequency_grid()
    for order in range(1, max_order + 1):
        if mask_error(f, ideal_gain(f, order)) <= config.SUCCESS_THRESHOLD:
            return order
    return None


def _values(r):
    f_low, f_high = design_band()
    bandwidth = 2 * np.pi * (f_high - f_low)
    w0_squared = (2 * np.pi) ** 2 * f_low * f_high
    l_proto, c_proto = np.sqrt(2), 1 / np.sqrt(2)           # normalised prototype (R = 1)
    return {"R": r,
            "Ls": r * l_proto / bandwidth, "Cs": bandwidth / (r * l_proto * w0_squared),
            "Cp": c_proto / (r * bandwidth), "Lp": r * bandwidth / (c_proto * w0_squared)}


def _in_ranges(values):
    return all(config.VALUE_RANGES[kind][0] <= values[key] <= config.VALUE_RANGES[kind][1]
               for key, kind in (("Ls", "L"), ("Cs", "C"), ("Cp", "C"), ("Lp", "L")))


def realisation():
    """Return (tree_a, tree_b, values) with every component inside its allowed range."""
    low, high = config.VALUE_RANGES["R"]
    candidates = [r for r in np.logspace(np.log10(low), np.log10(high), 400)
                  if _in_ranges(_values(r))]
    if not candidates:
        raise RuntimeError("no value of R keeps all components inside their ranges")
    v = _values(candidates[len(candidates) // 2])
    tree_a = Node("SERIES", left=Node("L", v["Ls"]), right=Node("C", v["Cs"]))
    tree_a.left.value, tree_a.right.value = v["Ls"], v["Cs"]
    tree_b = Node("PARALLEL", left=Node("R", v["R"]),
                  right=Node("PARALLEL", left=Node("C", v["Cp"]), right=Node("L", v["Lp"])))
    tree_b.left.value, tree_b.right.right.value = v["R"], v["Lp"]
    tree_b.right.left.value = v["Cp"]
    assert is_valid(tree_a, config.MAX_DEPTH) and is_valid(tree_b, config.MAX_DEPTH)
    return tree_a, tree_b, v


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")

    with config.override(MASK_NAME="bandpass"):
        order = minimal_order()
        f_low, f_high = design_band()
        print(f"Butterworth band-pass: minimal order = {order} "
              f"(-3 dB at {f_low:.0f} Hz and {f_high:.0f} Hz)")
        if order != 2:
            raise SystemExit("The automatic realisation is only coded for order 2.")
        tree_a, tree_b, v = realisation()
        error, n_nodes = evaluate_circuit(tree_a, tree_b)
        print(f"A: {to_text(tree_a)}\nB: {to_text(tree_b)}")
        print(f"mask error = {error:.3g} | {n_nodes} nodes | fitness = {score(error, n_nodes):.2f}")

        f = np.logspace(1, 5, 2000)
        _, gain = gain_curve(tree_a, tree_b, f)
        deviation = np.max(np.abs(gain - ideal_gain(f, 2)))
        print(f"maximum deviation circuit / formula: {deviation:.2e} dB")
        assert deviation < 1e-6

        fig, ax = plt.subplots(figsize=(9, 5))
        plotting.draw_mask(ax)
        plotting.plot_response(ax, f, gain, f"Butterworth (order 2, {n_nodes} nodes)")
        plotting.finish_axes(ax, "Butterworth reference against the voice band-pass mask")
        fig.tight_layout()
        fig.savefig("results/butterworth_response.png", dpi=150)
        schematic.draw_circuit(tree_a, tree_b, "Reference: Butterworth band-pass, order 2"
                               ).savefig("results/butterworth_schematic.png", dpi=150)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
