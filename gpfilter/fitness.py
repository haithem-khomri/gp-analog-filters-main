"""Scoring of a circuit: mask error and complexity (lower fitness is better)."""
import numpy as np

from . import config
from .circuit import gain_curve
from .tree import size

INVALID_SCORE = 1e9


def mask_error(f, gain):
    """Sum over test frequencies of the distance (dB) between the gain and the mask.

    0 means the curve stays inside the mask at every test frequency.
    """
    mask = config.mask()
    error = np.zeros_like(gain)

    for low, high, gain_min, gain_max in config.passband_specs(mask):
        zone = (f >= low) & (f <= high)
        too_high = np.maximum(0, gain - gain_max)
        too_low = np.maximum(0, gain_min - gain)
        error[zone] = (too_high + too_low)[zone]

    for low, high, ceiling in config.stopband_specs(mask):
        zone = (f >= low) & (f <= high)
        error[zone] = np.maximum(0, gain - ceiling)[zone]

    return float(np.minimum(error, config.MAX_ERROR_PER_POINT).sum())


def evaluate_circuit(tree_a, tree_b):
    """Return ``(mask error, number of nodes)``; error and size are kept separate."""
    f, gain = gain_curve(tree_a, tree_b)
    n_nodes = size(tree_a) + size(tree_b)
    if not np.all(np.isfinite(gain)):
        return INVALID_SCORE, n_nodes
    return mask_error(f, gain), n_nodes


def score(error, n_nodes):
    """Single-objective fitness F = E + lambda * N."""
    return error + config.PENALTY_PER_NODE * n_nodes


def fitness(tree_a, tree_b):
    return score(*evaluate_circuit(tree_a, tree_b))
