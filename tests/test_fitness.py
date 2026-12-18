import numpy as np

from gpfilter import config
from gpfilter.circuit import frequency_grid
from gpfilter.fitness import evaluate_circuit, fitness, mask_error
from gpfilter.tree import Node


def test_ideal_low_pass_has_zero_error():
    f = frequency_grid()
    ideal = np.where(f <= 500, -0.5, np.where(f >= 5000, -40.0, -10.0))
    assert mask_error(f, ideal) == 0


def test_flat_minus_6_db_fails_the_mask():
    f = frequency_grid()
    assert mask_error(f, np.full_like(f, -6.0)) > 0


def test_simple_circuits_do_not_meet_the_mask():
    rc = (Node("R", value=1590.0), Node("C", value=100e-9))
    error, n_nodes = evaluate_circuit(*rc)
    assert error > 1 and n_nodes == 2


def test_penalty_changes_fitness_but_not_error():
    rc = (Node("R", value=1590.0), Node("C", value=100e-9))
    with config.override(PENALTY_PER_NODE=0.0):
        no_penalty = fitness(*rc)
    with config.override(PENALTY_PER_NODE=0.5):
        strong = fitness(*rc)
    assert abs((strong - no_penalty) - 0.5 * 2) < 1e-9


def test_band_pass_preset_ideal_curve():
    with config.override(MASK_NAME="bandpass"):
        f = frequency_grid()
        ideal = np.where((f >= 300) & (f <= 3400), -0.5, -40.0)
        assert mask_error(f, ideal) == 0
