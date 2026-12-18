"""All tunable parameters of the project.

Other modules read these values at call time (``config.NAME``), so an
experiment can change them temporarily with :func:`override`::

    with config.override(MAX_DEPTH=3, PENALTY_PER_NODE=0.0):
        ...  # runs here use depth 3 and no complexity penalty
"""
from contextlib import contextmanager

# ---------------------------------------------------------------- components
COMPONENTS = ["R", "C", "L"]            # kinds allowed as tree leaves
VALUE_RANGES = {                         # sampled log-uniformly
    "R": (10.0, 1e6),                    # ohm
    "C": (100e-12, 10e-6),               # farad
    "L": (10e-6, 100e-3),                # henry
}
MAX_DEPTH = 4                            # maximum depth of each tree

# NCITIS'26 divider: ideal voltage source, open load. Heritage masks replace
# these with a 600 ohm line output and a 10 kohm sound-card input.
SOURCE_RESISTANCE = 0.0                  # ohm, in series with tree A
LOAD_RESISTANCE = float("inf")           # ohm, in parallel with tree B

# --------------------------------------------------------------- test points
F_MIN, F_MAX = 10.0, 100e3               # Hz
N_LOG_FREQ = 52                          # log-spaced points; band edges are added

# ------------------------------------------------------------- frequency mask
# passband      : (f_low, f_high) in Hz, gain must lie in passband_gain (dB)
# passbands     : optional list of passbands (a notch leaves a gap between them)
# stopbands     : (f_low, f_high) using stopband_max_gain, or
#                 (f_low, f_high, max_gain_db) when one ceiling is not enough.
#                 A zero-width band (f, f) tests that single frequency.
# extra_frequencies : additional test points (50 Hz = mains hum)
#
# Optional per-mask keys (the paper masks omit them and keep the NCITIS'26
# unloaded divider, sampled inside VALUE_RANGES):
#   source_resistance, load_resistance, value_ranges, fine_value_mutation
#
# Heritage speech mask, and why it is not a literal -30 dB wall at 6 kHz.
# The engine only builds one series arm ZA and one shunt arm ZB. Holding
# 300 Hz-3.4 kHz inside [-1, 0] dB between 600 ohm and 10 kohm leaves about
# -8 dB at 6 kHz and reaches -30 dB near 25 kHz (checked on a 4-component
# E24 circuit). The mask therefore keeps the three archive frequencies:
# -30 dB at 50 Hz, the voice band at [-1, 0] dB, hiss already falling at
# 6 kHz (<= -6 dB) and rejected by 30 dB from 25 kHz up.
HERITAGE_RANGES = {
    "R": (10.0, 1e6),
    "C": (100e-12, 22e-6),               # farad; headroom around the 1.8 uF notch
    "L": (10e-6, 10.0),                  # henry; a deep 50 Hz trap needs several H
}
MASKS = {
    "lowpass": {                         # target of the NCITIS'26 paper
        "passband": (10.0, 500.0),
        "passband_gain": (-1.0, 0.0),
        "stopbands": [(5e3, 100e3)],
        "stopband_max_gain": -30.0,
        "extra_frequencies": [50.0],
    },
    "lowpass_paper_run": {               # EXACT mask of the runs behind the paper's tables
        "passband": (10.0, 500.0),       # (see README, "Known discrepancy"): its stopband
        "passband_gain": (-1.0, 0.0),    # list contains (0, 0), i.e. an unintended check
        "stopbands": [(0.0, 0.0), (5e3, 100e3)],   # at f = 0 Hz (56 test points, not 52)
        "stopband_max_gain": -30.0,
        "extra_frequencies": [50.0],
    },
    "bandpass": {                        # voice band-pass (earlier study)
        "passband": (300.0, 3400.0),
        "passband_gain": (-3.0, 0.0),
        "stopbands": [(10.0, 60.0), (10e3, 100e3)],
        "stopband_max_gain": -15.0,
        "extra_frequencies": [50.0],
    },
    # Piste 1 — oral archives. Rs = 600 ohm line output, RL = 10 kohm sound-card
    # input, both stored on the mask so selecting it terminates the divider.
    "speech_heritage": {
        "passband": (300.0, 3400.0),
        "passband_gain": (-1.0, 0.0),
        "stopbands": [(50.0, 50.0, -30.0), (6e3, 100e3, -6.0), (25e3, 100e3, -30.0)],
        "extra_frequencies": [50.0, 300.0, 3400.0, 6000.0, 25000.0],
        "source_resistance": 600.0,
        "load_resistance": 10e3,
        "value_ranges": HERITAGE_RANGES,
        "fine_value_mutation": True,
    },
    "notch_heritage": {                  # keep 20 Hz-15 kHz, hole only around 50 Hz
        "passbands": [(20.0, 35.0), (80.0, 15000.0)],
        "passband_gain": (-1.0, 0.0),
        "stopbands": [(50.0, 50.0, -30.0)],
        "extra_frequencies": [20.0, 50.0, 80.0, 1000.0, 15000.0],
        "source_resistance": 600.0,
        "load_resistance": 10e3,
        "value_ranges": HERITAGE_RANGES,
        "fine_value_mutation": True,
    },
}
MASK_NAME = "lowpass"

# Paper mutations jump by up to 2x. Heritage masks turn on a finer value step
# so a 50 Hz LC product can be tuned; the flag stays off for NCITIS runs.
FINE_VALUE_MUTATION = False


def mask():
    """Return the active mask (a dict, see ``MASKS``)."""
    return MASKS[MASK_NAME]


def passband_specs(mask_dict=None):
    """Passbands as ``(low, high, gain_min_db, gain_max_db)``."""
    mask_dict = mask() if mask_dict is None else mask_dict
    default = tuple(mask_dict["passband_gain"])
    if "passbands" not in mask_dict:
        low, high = mask_dict["passband"]
        return [(float(low), float(high), float(default[0]), float(default[1]))]
    listed = mask_dict.get("passband_gains")
    specs = []
    for index, band in enumerate(mask_dict["passbands"]):
        if len(band) == 4:
            specs.append(tuple(float(item) for item in band))
        elif listed is not None:
            gain_min, gain_max = listed[index]
            specs.append((float(band[0]), float(band[1]), float(gain_min), float(gain_max)))
        else:
            specs.append((float(band[0]), float(band[1]), float(default[0]), float(default[1])))
    return specs


def passband_intervals(mask_dict=None):
    """Passbands of a mask as a list of ``(low, high)`` in Hz."""
    return [(low, high) for low, high, _gain_min, _gain_max in passband_specs(mask_dict)]


def stopband_specs(mask_dict=None):
    """Stopbands as ``(low, high, max_gain_db)``."""
    mask_dict = mask() if mask_dict is None else mask_dict
    ceiling = mask_dict.get("stopband_max_gain", -30.0)
    specs = []
    for band in mask_dict["stopbands"]:
        if len(band) == 3:
            specs.append((float(band[0]), float(band[1]), float(band[2])))
        else:
            specs.append((float(band[0]), float(band[1]), float(ceiling)))
    return specs


def termination(mask_dict=None):
    """``(Rs, RL)`` in ohm. Paper masks: ideal source, open load."""
    mask_dict = mask() if mask_dict is None else mask_dict
    rs = mask_dict.get("source_resistance", SOURCE_RESISTANCE)
    rl = mask_dict.get("load_resistance", LOAD_RESISTANCE)
    return float(rs), float(rl)


def active_ranges(mask_dict=None):
    """Component ranges used to draw, mutate and validate values."""
    mask_dict = mask() if mask_dict is None else mask_dict
    return mask_dict.get("value_ranges", VALUE_RANGES)


def fine_value_mutation(mask_dict=None):
    mask_dict = mask() if mask_dict is None else mask_dict
    return bool(mask_dict.get("fine_value_mutation", FINE_VALUE_MUTATION))


# ------------------------------------------------------- genetic algorithm
POPULATION_SIZE = 200
N_GENERATIONS = 100
CROSSOVER_RATE = 0.80
MUTATION_RATE = 0.15                     # per tree
N_ELITES = 2
TOURNAMENT_SIZE = 3
SEED = 42

# ------------------------------------------------------------------ fitness
PENALTY_PER_NODE = 0.1                   # lambda in F = E + lambda * N
MAX_ERROR_PER_POINT = 100.0              # dB, cap on the violation at one frequency
SUCCESS_THRESHOLD = 1e-9                 # mask error below this counts as success


@contextmanager
def override(**params):
    """Temporarily change parameters; they are restored on exit."""
    unknown = [name for name in params if name not in globals()]
    if unknown:
        raise AttributeError(f"unknown config parameter(s): {unknown}")
    saved = {name: globals()[name] for name in params}
    globals().update(params)
    try:
        yield
    finally:
        globals().update(saved)
