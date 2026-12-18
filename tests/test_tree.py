import random

from gpfilter import config
from gpfilter.tree import (Node, copy_tree, depth, from_text, is_valid, list_nodes,
                           random_tree, replace_content, size, to_text)


def test_random_trees_are_valid():
    random.seed(0)
    for _ in range(1000):
        assert is_valid(random_tree(config.MAX_DEPTH), config.MAX_DEPTH)


def test_copy_is_independent():
    random.seed(1)
    original = random_tree(config.MAX_DEPTH)
    text = to_text(original)
    clone = copy_tree(original)
    for node in list_nodes(clone):
        if node.is_leaf():
            node.value *= 2
    assert to_text(original) == text
    assert to_text(clone) != text


def test_replace_content_copies_subtree():
    target = Node("R", value=100.0)
    source = Node("SERIES", left=Node("C", value=1e-6), right=Node("L", value=1e-3))
    replace_content(target, source)
    assert to_text(target) == to_text(source)
    source.left.value = 5e-6                      # the target must not follow
    assert target.left.value == 1e-6


def test_text_round_trip():
    random.seed(2)
    for _ in range(200):
        tree = random_tree(config.MAX_DEPTH)
        assert to_text(from_text(to_text(tree, 12)), 12) == to_text(tree, 12)


def test_depth_and_size():
    leaf = Node("R", value=10.0)
    tree = Node("PARALLEL", left=leaf, right=Node("SERIES", left=leaf, right=leaf))
    assert depth(leaf) == 1 and size(leaf) == 1
    assert depth(tree) == 3 and size(tree) == 5
