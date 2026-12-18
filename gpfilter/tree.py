"""Tree representation of one impedance (leaves = R, C, L; nodes = series/parallel).

A circuit is made of two such trees, see :mod:`gpfilter.genetics`.
Every tree is a valid circuit by construction, whatever crossover or
mutation did to it.
"""
import math
import random

from . import config

LEAF_KINDS = ("R", "C", "L")
LINK_KINDS = ("SERIES", "PARALLEL")


class Node:
    """One node: ``kind`` is a leaf kind (with ``value``) or a link kind (two children)."""

    def __init__(self, kind, value=None, left=None, right=None):
        self.kind = kind
        self.value = value
        self.left = left
        self.right = right

    def is_leaf(self):
        return self.kind in LEAF_KINDS


# ------------------------------------------------------------ random generation
def draw_value(kind):
    """Draw a component value log-uniformly inside its allowed range."""
    low, high = config.active_ranges()[kind]
    return 10 ** random.uniform(math.log10(low), math.log10(high))


def random_tree(max_depth, depth=1):
    """Random tree of depth <= max_depth (a leaf is drawn with probability 0.3)."""
    if depth >= max_depth or random.random() < 0.3:
        kind = random.choice(config.COMPONENTS)
        return Node(kind, value=draw_value(kind))
    kind = random.choice(LINK_KINDS)
    return Node(kind,
                left=random_tree(max_depth, depth + 1),
                right=random_tree(max_depth, depth + 1))


# ------------------------------------------------------------------- utilities
def copy_tree(node):
    """Deep copy: the copy is independent of the original."""
    if node is None:
        return None
    return Node(node.kind, node.value, copy_tree(node.left), copy_tree(node.right))


def list_nodes(node):
    """All nodes of the tree (root included), parents before children."""
    if node is None:
        return []
    return [node] + list_nodes(node.left) + list_nodes(node.right)


def depth(node):
    """Number of levels (a single leaf has depth 1)."""
    if node.is_leaf():
        return 1
    return 1 + max(depth(node.left), depth(node.right))


def size(node):
    """Total number of nodes (leaves and links)."""
    return len(list_nodes(node))


def replace_content(target, source):
    """Turn ``target`` into a copy of the subtree ``source`` (in place)."""
    new = copy_tree(source)
    target.kind, target.value = new.kind, new.value
    target.left, target.right = new.left, new.right


# --------------------------------------------------------------------- text I/O
def to_text(node, digits=3):
    """Readable form, e.g. ``PARALLEL(R(1.59e+03), C(1e-07))``."""
    if node.is_leaf():
        return f"{node.kind}({node.value:.{digits}g})"
    return f"{node.kind}({to_text(node.left, digits)}, {to_text(node.right, digits)})"


def from_text(text):
    """Inverse of :func:`to_text`."""
    text = text.strip()
    head, _, rest = text.partition("(")
    rest = rest[:-1]                        # drop the closing parenthesis
    if head in LEAF_KINDS:
        return Node(head, value=float(rest))
    level = 0
    for i, char in enumerate(rest):         # split at the top-level comma
        level += (char == "(") - (char == ")")
        if char == "," and level == 0:
            return Node(head, left=from_text(rest[:i]), right=from_text(rest[i + 1:]))
    raise ValueError(f"cannot parse tree: {text!r}")


# --------------------------------------------------------------------- validity
def is_valid(node, max_depth):
    """True if the tree respects every structural rule of the project."""
    return depth(node) <= max_depth and _structure_ok(node)


def _structure_ok(node):
    if node.is_leaf():
        low, high = config.active_ranges()[node.kind]
        return (node.value is not None
                and low * (1 - 1e-9) <= node.value <= high * (1 + 1e-9)
                and node.left is None and node.right is None)
    if node.kind in LINK_KINDS:
        return (node.left is not None and node.right is not None
                and _structure_ok(node.left) and _structure_ok(node.right))
    return False
