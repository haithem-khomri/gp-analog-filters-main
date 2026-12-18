"""Frequency response of a circuit (closed-form impedances, no simulator)."""
import math

import numpy as np

from . import config


def frequency_grid():
    """Log-spaced grid plus the mask band edges and the extra frequencies."""
    mask = config.mask()
    grid = np.logspace(np.log10(config.F_MIN), np.log10(config.F_MAX),
                       config.N_LOG_FREQ)
    edges = []
    for low, high in config.passband_intervals(mask):
        edges += [low, high]
    edges += list(mask.get("extra_frequencies", ()))
    for low, high, _ceiling in config.stopband_specs(mask):
        edges += [low, high]
    return np.unique(np.concatenate([grid, edges]))


def impedance(node, f):
    """Complex impedance of a tree at every frequency of ``f`` (recursive)."""
    omega = 2 * np.pi * f
    if node.kind == "R":
        return np.full(f.shape, node.value, dtype=complex)
    if node.kind == "C":
        return 1 / (1j * omega * node.value)
    if node.kind == "L":
        return 1j * omega * node.value
    z_left = impedance(node.left, f)
    z_right = impedance(node.right, f)
    if node.kind == "SERIES":
        return z_left + z_right
    return z_left * z_right / (z_left + z_right)          # PARALLEL


def transfer(tree_a, tree_b, f):
    """Voltage divider seen from a source Rs through a load RL.

    Unloaded (the NCITIS'26 case, Rs = 0 and RL infinite):
        Vs/Ve = Z_B / (Z_A + Z_B)
    Terminated:
        Vs/Ve = (Z_B || RL) / (Rs + Z_A + Z_B || RL)
    """
    rs, rl = config.termination()
    with np.errstate(all="ignore"):
        z_a = impedance(tree_a, f)
        z_b = impedance(tree_b, f)
        if rs == 0.0 and math.isinf(rl):
            return z_b / (z_a + z_b)
        z_series = z_a + rs
        if math.isinf(rl):
            z_shunt = z_b
        else:
            z_shunt = z_b * rl / (z_b + rl)
        return z_shunt / (z_series + z_shunt)


def gain_db(h):
    """Gain in dB; absurd values are mapped to safe bounds (floor: -240 dB)."""
    magnitude = np.nan_to_num(np.abs(h), nan=0.0, posinf=1e6)
    return 20 * np.log10(np.maximum(magnitude, 1e-12))


def gain_curve(tree_a, tree_b, f=None):
    """Return ``(frequencies, gain in dB)`` of a circuit."""
    if f is None:
        f = frequency_grid()
    with np.errstate(all="ignore"):
        h = transfer(tree_a, tree_b, f)
    return f, gain_db(h)
