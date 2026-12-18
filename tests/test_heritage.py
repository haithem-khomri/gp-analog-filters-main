"""Piste 1: terminated divider, heritage masks, E24 parts, audio metrics."""
import numpy as np

from gpfilter import config
from gpfilter.circuit import gain_curve
from gpfilter.e24 import nearest_e24, on_e24, project_to_e24
from gpfilter.fitness import evaluate_circuit, mask_error
from gpfilter.heritage import (align, apply_circuit, degrade, reference_notch,
                               reference_speech, restoration_metrics, si_sdr, stoi,
                               synthesize_voice)
from gpfilter.tree import Node, is_valid


def test_termination_matches_the_loaded_divider():
    # Zsh = 10k || 10k = 5k; H = 5k / (600 + 600 + 5k)
    with config.override(SOURCE_RESISTANCE=600.0, LOAD_RESISTANCE=10e3):
        _, gain = gain_curve(Node("R", value=600.0), Node("R", value=10e3),
                             np.array([1000.0]))
    expected = 20 * np.log10(5000.0 / 6200.0)
    assert gain[0] == np.float64(expected) or abs(gain[0] - expected) < 1e-9


def test_paper_grid_is_unchanged():
    from gpfilter.circuit import frequency_grid
    assert len(frequency_grid()) == 55
    with config.override(MASK_NAME="lowpass_paper_run"):
        grid = frequency_grid()
    assert len(grid) == 56 and grid[0] == 0.0


def _dense(mask_name):
    freqs = np.logspace(np.log10(config.F_MIN), np.log10(config.F_MAX), 3000)
    return np.unique(np.append(freqs, [20, 50, 80, 300, 3400, 6000, 25000]))


def test_reference_speech_meets_the_mask_on_e24_parts():
    with config.override(MASK_NAME="speech_heritage"):
        tree_a, tree_b = reference_speech()
        assert is_valid(tree_a, config.MAX_DEPTH) and is_valid(tree_b, config.MAX_DEPTH)
        error, nodes = evaluate_circuit(tree_a, tree_b)
        assert error <= config.SUCCESS_THRESHOLD and nodes == 6
        _, gain = gain_curve(tree_a, tree_b, _dense("speech_heritage"))
        assert mask_error(_dense("speech_heritage"), gain) <= config.SUCCESS_THRESHOLD
        for node in (tree_a.left.left, tree_a.left.right, tree_a.right, tree_b):
            low, high = config.active_ranges()[node.kind]
            assert on_e24(node.value, low, high)


def test_reference_notch_meets_the_mask_on_e24_parts():
    with config.override(MASK_NAME="notch_heritage"):
        tree_a, tree_b = reference_notch()
        error, nodes = evaluate_circuit(tree_a, tree_b)
        assert error <= config.SUCCESS_THRESHOLD and nodes == 4
        _, gain = gain_curve(tree_a, tree_b, _dense("notch_heritage"))
        assert mask_error(_dense("notch_heritage"), gain) <= config.SUCCESS_THRESHOLD


def test_nearest_e24_and_projection_keep_the_speech_mask():
    with config.override(MASK_NAME="speech_heritage"):
        low, high = config.active_ranges()["L"]
        assert nearest_e24(5.45, low, high) == 5.6
        tree_a, tree_b = reference_speech()
        tree_a.right.value *= 1.04          # 24 mH -> still nearer 24 mH than 22 mH
        projected = project_to_e24(tree_a, tree_b, steps=200, seed=0)
        assert projected["meets_mask"]
        assert projected["snapped_error"] <= config.SUCCESS_THRESHOLD


def test_filter_removes_the_hum_and_keeps_a_tone():
    sample_rate = 16000
    n = sample_rate
    t = np.arange(n) / sample_rate
    tone = 0.2 * np.sin(2 * np.pi * 1000 * t)
    hum = 0.2 * np.sin(2 * np.pi * 50 * t)
    with config.override(MASK_NAME="notch_heritage"):
        restored = apply_circuit(*reference_notch(), tone + hum, sample_rate)
    spec = np.abs(np.fft.rfft(restored * np.hanning(n)))
    bins = np.fft.rfftfreq(n, 1 / sample_rate)
    assert spec[bins == 50][0] < 0.05 * spec[np.argmin(np.abs(bins - 1000))]


def test_alignment_and_si_sdr():
    clean = synthesize_voice(duration=1.2, sample_rate=16000, seed=2)
    delayed = np.concatenate([np.zeros(40), clean[:-40]])
    shifted, lag = align(clean, delayed, max_lag=200)
    assert lag == 40
    assert si_sdr(clean, delayed, max_lag=200) > 40
    assert si_sdr(clean, clean, max_lag=10) > 40


def test_degraded_voice_is_less_intelligible_than_the_clean_one():
    sample_rate = 16000
    clean = synthesize_voice(duration=1.5, sample_rate=sample_rate, seed=3)
    degraded = degrade(clean, sample_rate, hum_ratio=1.5, hiss_ratio=0.8, seed=3)
    assert stoi(clean, clean, sample_rate) > 0.95
    metrics = restoration_metrics(clean, degraded, clean, sample_rate)
    assert metrics["stoi_degraded"] < metrics["stoi_restored"]
    assert metrics["si_sdr_degraded_db"] < 20
