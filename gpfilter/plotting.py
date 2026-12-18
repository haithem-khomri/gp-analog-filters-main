"""Figures: frequency response against the mask, evolution curves, tree diagrams."""
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from . import config
from .circuit import frequency_grid

COLOURS = {"SERIES": "#4C78A8", "PARALLEL": "#F58518",
           "R": "#B0B0B0", "C": "#54A24B", "L": "#B279A2"}


# ------------------------------------------------------------------ tree drawing
def _positions(node, level, state, positions):
    if node.is_leaf():
        x = state["next_x"]
        state["next_x"] += 1
    else:
        x_left = _positions(node.left, level + 1, state, positions)
        x_right = _positions(node.right, level + 1, state, positions)
        x = (x_left + x_right) / 2
    positions[id(node)] = (x, -level)
    return x


def _draw_links(node, positions, ax):
    if node.is_leaf():
        return
    for child in (node.left, node.right):
        x1, y1 = positions[id(node)]
        x2, y2 = positions[id(child)]
        ax.plot([x1, x2], [y1, y2], color="black", linewidth=1, zorder=1)
        _draw_links(child, positions, ax)


def _draw_nodes(node, positions, ax):
    x, y = positions[id(node)]
    label = f"{node.kind}\n{node.value:.3g}" if node.is_leaf() else node.kind
    ax.text(x, y, label, ha="center", va="center", fontsize=9, zorder=2,
            bbox=dict(boxstyle="round", facecolor=COLOURS[node.kind]))
    if not node.is_leaf():
        _draw_nodes(node.left, positions, ax)
        _draw_nodes(node.right, positions, ax)


def draw_tree(node, ax, title=""):
    positions = {}
    _positions(node, 0, {"next_x": 0}, positions)
    _draw_links(node, positions, ax)
    _draw_nodes(node, positions, ax)
    ax.set_title(title)
    ax.axis("off")
    ax.margins(0.2)


# --------------------------------------------------- mask and frequency response
def draw_mask(ax):
    """Shade the forbidden zones of the active mask in red."""
    mask = config.mask()
    bottom, top = -80, 10
    red = dict(color="red", alpha=0.25)
    labelled = False

    def shade(freqs, y0, y1):
        nonlocal labelled
        style = dict(red)
        if not labelled:
            style["label"] = "Forbidden zone"
            labelled = True
        ax.fill_between(freqs, y0, y1, **style)

    for low, high, gain_min, gain_max in config.passband_specs(mask):
        if high > low:
            shade([low, high], gain_max, top)
            shade([low, high], bottom, gain_min)
    for low, high, ceiling in config.stopband_specs(mask):
        if high > low:
            shade([low, high], ceiling, top)
        elif low == high and low > 0:
            ax.plot([low, low], [ceiling, top], color="red", linewidth=2.0, alpha=0.9)


def plot_response(ax, f, gain, label, **style):
    ax.semilogx(f, gain, label=label, linewidth=2, **style)


def finish_axes(ax, title="Frequency response"):
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain (dB)")
    ax.set_title(title)
    ax.set_xlim(config.F_MIN, config.F_MAX)
    ax.set_ylim(-70, 5)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower center")


def plot_evolution(history, ax):
    generations = range(len(history["best_fitness"]))
    ax.semilogy(generations, history["best_fitness"], linewidth=2, label="Best individual")
    ax.semilogy(generations, history["median_fitness"], linestyle="--", label="Median")
    ax.set_xlabel("Generation")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Fitness (log scale, lower is better)")
    ax.set_title("Evolution of the fitness")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()


def save_run_figures(history, folder="results"):
    """Save the response, evolution and tree figures of one run."""
    os.makedirs(folder, exist_ok=True)
    best = history["best"]

    fig, ax = plt.subplots(figsize=(9, 5))
    draw_mask(ax)
    plot_response(ax, frequency_grid(), history["gain_curves"][-1],
                  f"Best circuit (error {best.error:.2f}, {best.n_nodes} nodes)")
    finish_axes(ax, "Frequency response of the best circuit")
    fig.tight_layout()
    fig.savefig(f"{folder}/response.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_evolution(history, ax)
    fig.tight_layout()
    fig.savefig(f"{folder}/evolution.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    draw_tree(best.tree_a, axes[0], "Tree A (input to output)")
    draw_tree(best.tree_b, axes[1], "Tree B (output to ground)")
    fig.tight_layout()
    fig.savefig(f"{folder}/trees.png", dpi=150)
