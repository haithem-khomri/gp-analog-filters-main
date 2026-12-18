import numpy as np

from gpfilter import config
from gpfilter.circuit import frequency_grid, gain_curve
from gpfilter.tree import Node


def R(v): return Node("R", value=v)
def C(v): return Node("C", value=v)
def L(v): return Node("L", value=v)


def test_rc_low_pass():
    f = np.array([1000.0, 5000.0])
    _, gain = gain_curve(R(1590), C(100e-9), f)
    assert abs(gain[0] + 3.0) < 0.1          # cutoff near 1 kHz
    assert abs(gain[1] + 14.1) < 0.2


def test_rc_high_pass():
    f = np.array([10.0, 100e3])
    _, gain = gain_curve(C(100e-9), R(1590), f)
    assert abs(gain[0] + 40.0) < 0.5
    assert gain[1] > -0.1


def test_equal_resistor_divider():
    _, gain = gain_curve(R(1000), R(1000))
    assert np.allclose(gain, -6.02, atol=0.01)


def test_lc_low_pass_far_above_resonance():
    f = np.array([15915.5])                  # ten times f0 = 1592 Hz
    _, gain = gain_curve(L(10e-3), C(1e-6), f)
    assert abs(gain[0] + 39.9) < 0.2


def test_frequency_grid_is_clean():
    grid = frequency_grid()
    assert (grid > 0).all() and (np.diff(grid) > 0).all()
    assert len(grid) == 55                   # 52 log-spaced + 50 Hz, 500 Hz, 5 kHz
    for edge in (500.0, 5000.0):
        assert edge in grid


def test_paper_run_preset_has_the_zero_hertz_point():
    with config.override(MASK_NAME="lowpass_paper_run"):
        grid = frequency_grid()
    assert len(grid) == 56 and grid[0] == 0.0
