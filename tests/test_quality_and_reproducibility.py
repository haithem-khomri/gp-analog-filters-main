import math

import numpy as np
import pytest

from gpfilter import config, evolution
from gpfilter.circuit import transfer
from gpfilter.quality import (BUTTERWORTH_Q, minus_3db_frequency, natural_frequency,
                              quality_factor, second_order_parameters)
from gpfilter.tree import Node


def leaf(kind, value):
    return Node(kind, value=value)


TOPOLOGY_1 = (leaf("L", 10e-3),
              Node("PARALLEL", left=leaf("C", 1e-6), right=leaf("R", 80.0)))
TOPOLOGY_2 = (Node("SERIES", left=leaf("L", 10e-3), right=leaf("R", 80.0)),
              leaf("C", 1e-6))


@pytest.mark.parametrize("trees, topology", [(TOPOLOGY_1, 1), (TOPOLOGY_2, 2)])
def test_closed_form_q_matches_the_circuit(trees, topology):
    found, r, l, c = second_order_parameters(*trees)
    assert found == topology
    q = quality_factor(topology, r, l, c)
    f0 = natural_frequency(l, c)
    gain_at_f0 = abs(transfer(*trees, np.array([f0]))[0])
    assert gain_at_f0 == pytest.approx(q, rel=1e-9)        # |H(j w0)| = Q


def test_minus_3db_frequency_is_exact():
    trees = TOPOLOGY_1
    _, r, l, c = second_order_parameters(*trees)
    q, f0 = quality_factor(1, r, l, c), natural_frequency(l, c)
    f3 = minus_3db_frequency(q, f0)
    assert abs(transfer(*trees, np.array([f3]))[0]) == pytest.approx(1 / math.sqrt(2), rel=1e-6)
    assert minus_3db_frequency(BUTTERWORTH_Q, f0) == pytest.approx(f0)


def test_unrecognised_structure_returns_none():
    assert second_order_parameters(leaf("R", 1.0), leaf("C", 1e-6)) is None


def test_runs_are_reproducible():
    with config.override(POPULATION_SIZE=40):
        first = evolution.run(seed=3, n_generations=5, verbose=False, stop_on_success=False)
        second = evolution.run(seed=3, n_generations=5, verbose=False, stop_on_success=False)
    assert first["best_fitness"] == second["best_fitness"]
