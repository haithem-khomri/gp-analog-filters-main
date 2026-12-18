"""Electrical schematic of an evolved circuit and an explanation figure."""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from . import config
from .circuit import impedance, transfer
from .tree import Node

BLACK = "#222222"
LINE_WIDTH = 1.8
BRANCH_GAP = 1.4           # vertical gap between two parallel branches
UNITS = {"R": "\u03a9", "C": "F", "L": "H"}


def engineering(value, unit):
    """1590 -> '1.59 k\u03a9', 1e-7 -> '100 nF'."""
    for factor, prefix in [(1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"),
                           (1e-6, "\u00b5"), (1e-9, "n"), (1e-12, "p")]:
        if abs(value) >= factor * 0.9999:
            return f"{value / factor:.3g} {prefix}{unit}"
    return f"{value:.3g} {unit}"


# ------------------------------------------------------------------- layout
def _measure(node):
    """(width, extent below the wire, extent above the wire)."""
    if node.is_leaf():
        return 2.0, 0.5, 0.95              # 0.95: room for the label
    w_left, below_left, above_left = _measure(node.left)
    w_right, below_right, above_right = _measure(node.right)
    if node.kind == "SERIES":
        return w_left + w_right, max(below_left, below_right), max(above_left, above_right)
    width = max(w_left, w_right) + 1.0
    return (width, BRANCH_GAP / 2 + above_right + below_right,
            BRANCH_GAP / 2 + below_left + above_left)


# ------------------------------------------------------------ recursive drawing
# ``to_fig`` converts local coordinates to figure coordinates (identity for
# tree A, a 90-degree rotation downwards for tree B).
def _wire(ax, to_fig, points):
    xs, ys = zip(*[to_fig(*p) for p in points])
    ax.plot(xs, ys, color=BLACK, linewidth=LINE_WIDTH, solid_capstyle="round", zorder=2)


def _component(node, ax, to_fig, x0, y0, rotated, name=None):
    def at(x, y):
        return (x0 + x, y0 + y)

    if node.kind == "R":
        _wire(ax, to_fig, [at(0, 0), at(.5, 0)])
        _wire(ax, to_fig, [at(.5, -.18), at(1.5, -.18), at(1.5, .18), at(.5, .18), at(.5, -.18)])
        _wire(ax, to_fig, [at(1.5, 0), at(2, 0)])
    elif node.kind == "C":
        _wire(ax, to_fig, [at(0, 0), at(.92, 0)])
        _wire(ax, to_fig, [at(.92, -.4), at(.92, .4)])
        _wire(ax, to_fig, [at(1.08, -.4), at(1.08, .4)])
        _wire(ax, to_fig, [at(1.08, 0), at(2, 0)])
    else:                                    # inductor: four half-circles
        _wire(ax, to_fig, [at(0, 0), at(.4, 0)])
        angles = np.linspace(np.pi, 0, 20)
        for k in range(4):
            centre = .55 + .3 * k
            _wire(ax, to_fig, [at(centre + .15 * np.cos(a), .15 * np.sin(a)) for a in angles])
        _wire(ax, to_fig, [at(1.6, 0), at(2, 0)])
    x, y = to_fig(x0 + 1, y0 + .55)
    ax.text(x - (.05 if rotated else 0), y,
            f"{name or node.kind}\n{engineering(node.value, UNITS[node.kind])}",
            ha="right" if rotated else "center", va="center" if rotated else "bottom",
            fontsize=9, color="#1f4e79", zorder=3)


def _draw(node, ax, to_fig, x0, y0, rotated):
    """Draw the block whose left terminal is at local position (x0, y0)."""
    width, below, _ = _measure(node)
    if node.is_leaf():
        _component(node, ax, to_fig, x0, y0, rotated)
        return
    if node.kind == "SERIES":
        w_left = _measure(node.left)[0]
        _draw(node.left, ax, to_fig, x0, y0, rotated)
        _draw(node.right, ax, to_fig, x0 + w_left, y0, rotated)
        return
    # PARALLEL: 'left' branch on top, 'right' branch below
    _, below_left, _ = _measure(node.left)
    _, _, above_right = _measure(node.right)
    y_top = y0 + BRANCH_GAP / 2 + below_left
    y_bottom = y0 - BRANCH_GAP / 2 - above_right
    x_in, x_out = x0 + .5, x0 + width - .5
    _wire(ax, to_fig, [(x0, y0), (x_in, y0)])
    _wire(ax, to_fig, [(x_out, y0), (x0 + width, y0)])
    _wire(ax, to_fig, [(x_in, y_bottom), (x_in, y_top)])
    _wire(ax, to_fig, [(x_out, y_bottom), (x_out, y_top)])
    for y_branch, branch in ((y_top, node.left), (y_bottom, node.right)):
        w_branch = _measure(branch)[0]
        _draw(branch, ax, to_fig, x_in, y_branch, rotated)
        _wire(ax, to_fig, [(x_in + w_branch, y_branch), (x_out, y_branch)])
    for x_dot in (x_in, x_out):
        x, y = to_fig(x_dot, y0)
        ax.plot(x, y, "o", color=BLACK, markersize=5, zorder=3)


# -------------------------------------------------------------- full schematic
def _vertical_resistor(ax, x, y_top, y_bot, label):
    """A resistor standing on a vertical wire, used for the load RL."""
    mid = (y_top + y_bot) / 2
    half = 0.7
    identity = lambda px, py: (px, py)
    _wire(ax, identity, [(x, y_top), (x, mid + half)])
    _wire(ax, identity, [(x - .18, mid + half), (x - .18, mid - half),
                         (x + .18, mid - half), (x + .18, mid + half),
                         (x - .18, mid + half)])
    _wire(ax, identity, [(x, mid - half), (x, y_bot)])
    ax.text(x + .28, mid, label, ha="left", va="center", fontsize=9, color="#1f4e79")


def draw_circuit(tree_a, tree_b, title="Synthesised circuit"):
    rs, rl = config.termination()
    w_a, below_a, above_a = _measure(tree_a)
    w_b, below_b, above_b = _measure(tree_b)
    x_a = 1.2
    if rs > 0:
        x_a = 3.5                            # leave the series source resistor in front of A
    x_out = max(x_a + w_a, above_b + 2.0)   # output node: far enough from the source
    stub = below_a + 0.8                      # wire down to tree B
    rail = -w_b - stub - 0.6                  # ordinate of the ground wire

    extra = 2.4 if np.isfinite(rl) else 0.0
    fig, ax = plt.subplots(figsize=(max(9, (x_out + below_b + 4 + extra) * .85),
                                    max(5, (above_a + w_b + 3) * .8)))
    identity = lambda x, y: (x, y)
    ax.set_aspect("equal")
    ax.axis("off")

    middle = rail / 2                         # source Ve
    _wire(ax, identity, [(0, 0), (0, middle + .45)])
    _wire(ax, identity, [(0, middle - .45), (0, rail)])
    ax.add_patch(Circle((0, middle), .45, fill=False, edgecolor=BLACK, linewidth=LINE_WIDTH))
    ax.text(0, middle, "~", ha="center", va="center", fontsize=16)
    ax.text(-.65, middle, "Ve", ha="right", va="center", fontsize=12, fontweight="bold")

    if rs > 0:
        _wire(ax, identity, [(0, 0), (1.2, 0)])
        _component(Node("R", value=rs), ax, identity, 1.2, 0, rotated=False, name="Rs")
        _wire(ax, identity, [(3.2, 0), (x_a, 0)])
    else:
        _wire(ax, identity, [(0, 0), (x_a, 0)])
    _draw(tree_a, ax, identity, x_a, 0, rotated=False)
    _wire(ax, identity, [(x_a + w_a, 0), (x_out, 0)])
    ax.add_patch(Rectangle((x_a, -below_a - .1), w_a, above_a + below_a + .2, fill=False,
                           linestyle="--", edgecolor="#4C78A8", linewidth=1.2))
    ax.text(x_a + w_a / 2, above_a + .35, "Block A  (impedance Z_A)", ha="center",
            color="#4C78A8", fontsize=11, fontweight="bold")

    rotated_b = lambda x, y: (x_out - y, -x - stub)      # block B (vertical)
    _draw(tree_b, ax, rotated_b, 0, 0, rotated=True)
    ax.add_patch(Rectangle((x_out - above_b - .1, -w_b - stub), above_b + below_b + .2, w_b,
                           fill=False, linestyle="--", edgecolor="#F58518", linewidth=1.2))
    ax.text(x_out + below_b + .3, -w_b / 2 - stub, "Block B\n(impedance Z_B)", ha="left",
            va="center", color="#F58518", fontsize=11, fontweight="bold")

    ax.plot(x_out, 0, "o", color=BLACK, markersize=6, zorder=3)   # output and ground
    x_vs = x_out + below_b + 3.2
    _wire(ax, identity, [(x_out, 0), (x_vs, 0)])
    ax.add_patch(Circle((x_vs, 0), .12, facecolor="white", edgecolor=BLACK,
                        linewidth=LINE_WIDTH, zorder=3))
    ax.text(x_vs + .3, 0, "Vs", ha="left", va="center", fontsize=12, fontweight="bold")
    _wire(ax, identity, [(x_out, 0), (x_out, -stub)])
    _wire(ax, identity, [(x_out, -w_b - stub), (x_out, rail)])
    _wire(ax, identity, [(0, rail), (x_out, rail)])
    for k, half_width in enumerate((.5, .32, .14)):               # ground symbol
        ax.plot([x_out - half_width, x_out + half_width], [rail - .15 - .15 * k] * 2,
                color=BLACK, linewidth=LINE_WIDTH)
    ax.plot([x_out, x_out], [rail, rail - .15], color=BLACK, linewidth=LINE_WIDTH)

    if np.isfinite(rl):
        x_rl = x_vs + 1.5
        _wire(ax, identity, [(x_vs, 0), (x_rl, 0)])
        _vertical_resistor(ax, x_rl, 0, rail, f"RL\n{engineering(rl, UNITS['R'])}")
        _wire(ax, identity, [(x_out, rail), (x_rl, rail)])

    ax.set_title(title, fontsize=13)
    ax.margins(.05)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- explanation
def _comment(z_a, z_b, gain):
    if gain > -3:
        relation = "dominates" if z_b > z_a else "is comparable to"
        return (f"|Z_B| = {engineering(z_b, UNITS['R'])} {relation} |Z_A| = "
                f"{engineering(z_a, UNITS['R'])}: most of the voltage appears across B. "
                f"The signal PASSES.")
    if gain > -20:
        return (f"|Z_A| = {engineering(z_a, UNITS['R'])} and |Z_B| = "
                f"{engineering(z_b, UNITS['R'])}: the voltage is shared and B receives "
                f"less and less. The signal is ATTENUATED.")
    return (f"|Z_A| = {engineering(z_a, UNITS['R'])} overwhelms |Z_B| = "
            f"{engineering(z_b, UNITS['R'])}: the voltage drops across A and almost "
            f"nothing is left at the output. The signal is BLOCKED.")


def illustration_frequencies():
    """One frequency in each passband and one in each stopband."""
    points = []
    for low, high in config.passband_intervals():
        if high > low > 0:
            points.append(("Passband", float(np.sqrt(low * high))))
    for low, high, _ceiling in config.stopband_specs():
        if high > low > 0:
            points.append(("Stopband", float(np.sqrt(low * high))))
        elif low == high and low > 0:
            points.append(("Rejection", float(low)))
    return points


def _measure_at(tree_a, tree_b, f):
    freq = np.array([f])
    rs, rl = config.termination()
    z_a = abs(impedance(tree_a, freq)[0] + rs)
    z_b_raw = impedance(tree_b, freq)[0]
    if np.isfinite(rl):
        z_shunt = z_b_raw * rl / (z_b_raw + rl)
        z_b = abs(np.nan_to_num(z_shunt, nan=rl, posinf=rl))
    else:
        z_b = abs(z_b_raw)
    h = transfer(tree_a, tree_b, freq)[0]
    gain = round(20 * np.log10(max(abs(h), 1e-12)), 1) + 0.0
    return z_a, z_b, h, gain


def explanation_figure(tree_a, tree_b):
    points = illustration_frequencies()
    fig, axes = plt.subplots(2, len(points), figsize=(4.4 * len(points), 7.5), squeeze=False)
    for col, (name, f) in enumerate(points):
        z_a, z_b, h, gain = _measure_at(tree_a, tree_b, f)
        ax = axes[0, col]
        ax.bar(["|Z_A|", "|Z_B|"], [z_a, z_b], color=["#4C78A8", "#F58518"])
        ax.set_yscale("log")
        ax.set_ylabel("Impedance (ohm)")
        ax.set_title(f"{name}: {engineering(f, 'Hz')}\ngain = {gain:.1f} dB")
        ax.grid(True, which="both", alpha=.3)

        ax = axes[1, col]
        t = np.linspace(0, 3 / f, 800)
        ax.plot(t * 1e3, np.cos(2 * np.pi * f * t), color="#999999", linewidth=1.8, label="Input Ve")
        ax.plot(t * 1e3, abs(h) * np.cos(2 * np.pi * f * t + np.angle(h)),
                color="#E45756", linewidth=2.2, label="Output Vs")
        ax.set_ylim(-1.15, 1.15)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Voltage (relative amplitude)")
        ax.grid(True, alpha=.3)
        ax.legend(loc="upper right", fontsize=8)
        fig.text((col + 0.5) / len(points), 0.015,
                 textwrap.fill(_comment(z_a, z_b, gain), int(126 / len(points))),
                 ha="center", va="bottom", fontsize=9)
    rs, rl = config.termination()
    if rs == 0.0 and not np.isfinite(rl):
        formula = "Vs/Ve = Z_B / (Z_A + Z_B)"
    else:
        formula = "Vs/Ve = (Z_B || RL) / (Rs + Z_A + Z_B || RL)"
    fig.suptitle(f"How the circuit passes or blocks a signal   ({formula})",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    return fig
