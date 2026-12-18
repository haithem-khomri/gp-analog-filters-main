"""Analytic quality factor of the four-node second-order circuits.

Two structures realise H(s) = 1 / (1 + a*s + b*s^2):

  topology 1:  A = L,      B = R // C    ->  Q = R * sqrt(C / L)
  topology 2:  A = R + L,  B = C         ->  Q = (1 / R) * sqrt(L / C)

In both cases the natural frequency is f0 = 1 / (2*pi*sqrt(L*C)) and
|H(j*2*pi*f0)| = Q.  A Butterworth (maximally flat) response has Q = 1/sqrt(2).
"""
import math

BUTTERWORTH_Q = 1 / math.sqrt(2)


def _leaf_values(node, link, kinds):
    """{kind: value} if ``node`` is ``link`` of two leaves of the given kinds, else None."""
    if node.kind != link or not (node.left.is_leaf() and node.right.is_leaf()):
        return None
    if {node.left.kind, node.right.kind} != set(kinds):
        return None
    return {node.left.kind: node.left.value, node.right.kind: node.right.value}


def second_order_parameters(tree_a, tree_b):
    """Return ``(topology, R, L, C)`` for a recognised circuit, else ``None``."""
    if tree_a.kind == "L" and (values := _leaf_values(tree_b, "PARALLEL", "RC")):
        return 1, values["R"], tree_a.value, values["C"]
    if tree_b.kind == "C" and (values := _leaf_values(tree_a, "SERIES", "RL")):
        return 2, values["R"], values["L"], tree_b.value
    return None


def quality_factor(topology, r, l, c):
    if topology == 1:
        return r * math.sqrt(c / l)
    return math.sqrt(l / c) / r


def natural_frequency(l, c):
    """f0 in Hz."""
    return 1 / (2 * math.pi * math.sqrt(l * c))


def minus_3db_frequency(q, f0):
    """Frequency where the gain of the second-order low-pass is -3 dB.

    Equals f0 only for q = 1/sqrt(2); slightly lower for smaller q.
    Solves (1 - x^2)^2 + x^2 / q^2 = 2 with x = f / f0.
    """
    b = 1 / q ** 2 - 2
    x_squared = (-b + math.sqrt(b * b + 4)) / 2
    return f0 * math.sqrt(x_squared)
