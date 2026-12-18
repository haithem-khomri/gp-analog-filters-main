"""Snap evolved component values onto the commercial E24 series.

Nearest-value rounding comes first. If that misses the mask, a short search
walks each leaf to a neighbouring E24 value. Topologies are left untouched.
"""
import math

from . import config
from .fitness import evaluate_circuit
from .tree import copy_tree, list_nodes

# IEC 60063 E24 mantissas, one decade.
E24_MANTISSA = (
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
    3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1,
)


def e24_catalog(low, high):
    """E24 values inside ``[low, high]``, ascending."""
    if low <= 0 or high < low:
        raise ValueError(f"bad range: {low}, {high}")
    values = []
    exponent = math.floor(math.log10(low))
    while exponent < 12:
        decade = 10.0 ** exponent
        if decade > high * 10:
            break
        for mantissa in E24_MANTISSA:
            value = mantissa * decade
            if low * (1 - 1e-12) <= value <= high * (1 + 1e-12):
                values.append(value)
        exponent += 1
    if not values:
        raise ValueError(f"no E24 value inside [{low}, {high}]")
    return values


def nearest_e24(value, low, high):
    """E24 value in ``[low, high]`` closest to ``value`` on a log scale."""
    catalog = e24_catalog(low, high)
    target = min(max(value, low), high)
    return min(catalog, key=lambda item: abs(math.log(item / target)))


def on_e24(value, low, high, tol=1e-6):
    """True if ``value`` matches an in-range E24 number."""
    catalog = e24_catalog(low, high)
    return any(abs(value - item) <= tol * item for item in catalog)


def _leaves(tree_a, tree_b):
    return [node for node in list_nodes(tree_a) + list_nodes(tree_b) if node.is_leaf()]


def _with_values(tree_a, tree_b, values):
    clone_a, clone_b = copy_tree(tree_a), copy_tree(tree_b)
    leaves = _leaves(clone_a, clone_b)
    if len(leaves) != len(values):
        raise RuntimeError("leaf count changed while assigning E24 values")
    for node, value in zip(leaves, values):
        node.value = value
    return clone_a, clone_b


def _catalog_index(value, low, high):
    catalog = e24_catalog(low, high)
    index = min(range(len(catalog)), key=lambda i: abs(math.log(catalog[i] / value)))
    return catalog, index


def _neighbours(value, low, high, radius=1):
    catalog, index = _catalog_index(value, low, high)
    start = max(0, index - radius)
    stop = min(len(catalog), index + radius + 1)
    return catalog[start:stop]


def project_to_e24(tree_a, tree_b, radius=2, seed=0, steps=None):
    """Round onto E24, then walk at most ``radius`` catalog steps per part.

    The walk only accepts a lower mask error, and no value may leave the
    ``radius`` neighbourhood of the first rounding. That is a commercial
    adjustment, not a second optimiser.

    Keys: ``tree_a``, ``tree_b``, ``error``, ``n_nodes``, ``snapped_error``,
    ``meets_mask``. ``seed`` and ``steps`` are accepted so older callers keep
    working; the walk itself is deterministic.
    """
    del seed, steps
    ranges = config.active_ranges()
    leaves = _leaves(tree_a, tree_b)
    kinds = [node.kind for node in leaves]
    snapped = [nearest_e24(node.value, *ranges[kind]) for node, kind in zip(leaves, kinds)]
    origins = []
    for value, kind in zip(snapped, kinds):
        _catalog, index = _catalog_index(value, *ranges[kind])
        origins.append(index)

    def score(values):
        return evaluate_circuit(*_with_values(tree_a, tree_b, values))

    def allowed(index, candidate):
        catalog, cand_index = _catalog_index(candidate, *ranges[kinds[index]])
        return abs(cand_index - origins[index]) <= radius and catalog[cand_index] == candidate

    snapped_error, snapped_nodes = score(snapped)
    best_values = list(snapped)
    best_error, best_nodes = snapped_error, snapped_nodes
    values = list(snapped)
    current_error = snapped_error
    improved = True
    passes = 0
    while improved and current_error > config.SUCCESS_THRESHOLD and passes < 12:
        improved = False
        passes += 1
        for index, kind in enumerate(kinds):
            for candidate in _neighbours(values[index], *ranges[kind], radius=1):
                if candidate == values[index] or not allowed(index, candidate):
                    continue
                trial = list(values)
                trial[index] = candidate
                error, n_nodes = score(trial)
                if error < current_error - 1e-12:
                    values = trial
                    current_error = error
                    improved = True
                    if error < best_error:
                        best_values, best_error, best_nodes = list(trial), error, n_nodes

    best_a, best_b = _with_values(tree_a, tree_b, best_values)
    return {
        "tree_a": best_a,
        "tree_b": best_b,
        "error": best_error,
        "n_nodes": best_nodes,
        "snapped_error": snapped_error,
        "meets_mask": best_error <= config.SUCCESS_THRESHOLD,
    }
