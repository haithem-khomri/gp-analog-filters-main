# gp-analog-filters

Genetic programming (GP) that synthesises passive analog filters (R, C, L) from a
frequency-response mask alone, with no circuit simulator.
Code accompanying the NCITIS'26 paper *"Automatic Synthesis of Passive Analog Filters
by Genetic Programming"* (S. Boumedien, B. Chaghi, D. A. Bounafa, M.-R. Abdessemed,
University of Batna 2).

**Idea.** A circuit is a pair of series/parallel trees (A: input to output, B: output to
ground) forming a voltage divider `Vs/Ve = Z_B / (Z_A + Z_B)`. Any tree is a valid
circuit, so crossover and mutation never need repair, and the gain is computed from
closed-form impedances. Fitness = mask error + `lambda` x number of nodes.

## Install and quick start

Python 3.10+.

```bash
pip install -r requirements.txt
python run_evolution.py --seed 42            # one evolution, figures in results/single_run/
python run_heritage.py --no-show             # Piste 1: archive masks, E24, spectrogram
python -m pytest                             # 34 tests, about 15 s
```

## Layout

```
gpfilter/                 library
  config.py               all parameters + frequency-mask presets (+ config.override)
  tree.py                 trees, random generation, copy, text I/O, validity
  circuit.py              impedances, transfer function, gain, test-frequency grid
  e24.py                  snap R, L, C onto the E24 series and re-check the mask
  heritage.py             archive demo: degradation, H(jw), STOI, SI-SDR, figures
  fitness.py              mask error, node count, fitness
  genetics.py             individual, tournament, crossover, mutations, next generation
  evolution.py            the evolutionary loop (run) and persistence (save)
  quality.py              analytic quality factor Q of the four-node 2nd-order circuits
  plotting.py, schematic.py   figures and electrical schematic
run_evolution.py          one run + figures
run_heritage.py           Piste 1: speech and 50 Hz notch, E24 parts, audio demo
run_experiments.py        5 configurations x N seeds -> results/<name>/experiments.csv
analyse_results.py        statistics (Mann-Whitney, Bonferroni, A12, Fisher) + figures
random_search.py          random-search baseline (same evaluation budget as one GP run)
quality_factor.py         Q and f0 of the evolved four-node circuits
dense_check.py            re-check every final circuit on 5,000 frequencies
butterworth_reference.py  analytic Butterworth band-pass (earlier voice band-pass study)
tests/                    unit tests
results/                  data behind the paper (see below)
```

## Reproducing the paper

```bash
python run_experiments.py --seeds 10 --mask lowpass_paper_run --out results/paper_run
python analyse_results.py --no-show --folder results/paper_run
python random_search.py --mask lowpass_paper_run
python quality_factor.py --csv results/paper_run/experiments.csv --include-failed
python dense_check.py --mask lowpass_paper_run --csv results/paper_run/experiments.csv
```

Runs are seeded (`random.seed(seed)`, seeds 0-9): the same command gives the same circuits.
A full study (50 runs, 100 generations each) takes about 2 minutes on several cores.
One GP run uses 200 + 100 x 198 = 20,000 fitness evaluations, which is the random-search budget.

### Mask presets (`config.MASKS`)

| preset | description |
|---|---|
| `lowpass` | **default.** Passband 10-500 Hz in [-1, 0] dB, at most -30 dB from 5 kHz. 55 test frequencies (52 log-spaced + 50 Hz, 500 Hz, 5 kHz). |
| `lowpass_paper_run` | the mask of the runs that produced the paper's tables: same as `lowpass` plus an unintended stopband check at exactly 0 Hz (56 test points). See below. |
| `bandpass` | voice band-pass (300-3400 Hz, -3..0 dB; at most -15 dB at 10-60 Hz and above 10 kHz), earlier study. |
| `speech_heritage` | Piste 1, speech. 300 Hz–3.4 kHz in [-1, 0] dB, ≤ -30 dB at 50 Hz, ≤ -6 dB from 6 kHz and ≤ -30 dB from 25 kHz. Rs = 600 Ω, RL = 10 kΩ. |
| `notch_heritage` | Piste 1, music. 20–35 Hz and 80 Hz–15 kHz in [-1, 0] dB, ≤ -30 dB at 50 Hz. Same termination. |

### Known discrepancy: the 0 Hz test point

The experiments behind the paper's tables were run with a configuration in which the
"disabled" low stopband was set to `(0, 0)`. That adds a test frequency at 0 Hz where the
mask requires a gain below -30 dB, which is not part of the mask described in the paper.
The check is only satisfied through a numerical artifact (a capacitor in tree B makes the
DC transfer function evaluate to NaN, mapped to -240 dB). It does not change the
conclusions below, but it changes some details, so both masks are kept and the repository
reproduces both:

| quantity (10 seeds x 5 configurations) | `lowpass_paper_run` | `lowpass` (default) |
|---|---|---|
| runs with zero final error | 48/50 (the 2 failures: depth 3) | 48/50 (the 2 failures: depth 5) |
| median nodes: p4 / p3 / p5 / pen0 / pen0.5 | 4 / 4 / 5 / 16 / 4 | 4 / 4 / 4 / 15 / 4 |
| no penalty vs reference, nodes (Bonferroni p, A12) | 0.0002, 0.00 | 0.0005, 0.01 |
| depth 5 vs reference, nodes (raw p / Bonferroni p) | 0.014 / 0.057 | 0.76 / 1.0 |
| random search (20,000 evaluations) | 2/10, median 19 nodes | 2/10, median 19 nodes |
| successful 4-node circuits: n, median Q, \|Q-0.707\| < 0.10 | 31, 0.674, 31/31 | 29, 0.687, 29/29 |
| dense-grid check (5,000 frequencies) | 49/50 perfect, 1 violation | 47/50 perfect, 1 near-perfect, 2 violations |

Statistics are always computed against the first configuration (`RLC_p4`); "Bonferroni"
multiplies the raw Mann-Whitney p-value by the number of comparisons (4).

## Definitions

* **Success**: the returned best circuit has zero mask error (`SUCCESS_THRESHOLD`).
* **Mask error**: sum over test frequencies of the distance in dB to the mask (capped at 100 dB per point).
* **Time to success**: `first_success_generation` = first generation containing *any* perfect circuit;
  `best_ranked_success_generation` = first generation whose best-*ranked* circuit is perfect
  (the penalty can rank a smaller, slightly imperfect circuit first).
* **A12** = Pr[reference has more nodes than the configuration]; below 0.5 the configuration is larger.
* **Q**: topology 1 (A = L, B = R // C): Q = R sqrt(C/L); topology 2 (A = R + L, B = C): Q = sqrt(L/C) / R.
  f0 = 1 / (2 pi sqrt(LC)) is the natural frequency; it equals the -3 dB frequency only when Q = 1/sqrt(2).

## Relation to the original (French) code

Same algorithm, English names. Runs with the same seed and mask give the same trajectories
as the original code (checked generation by generation).

| original | here | | original | here |
|---|---|---|---|---|
| `arbre.py` | `gpfilter/tree.py` | | `type, valeur, gauche, droite` | `kind, value, left, right` |
| `circuit.py` | `gpfilter/circuit.py` | | `SERIE / PARALLELE` | `SERIES / PARALLEL` |
| `fitness.py` | `gpfilter/fitness.py` | | `Individu` | `Individual` |
| `genetique.py` | `gpfilter/genetics.py` | | `arbre_a / arbre_b` | `tree_a / tree_b` |
| `main.py` | `gpfilter/evolution.py` + `run_evolution.py` | | `erreur / complexite` | `error / n_nodes` |
| `experiences.py` | `run_experiments.py` | | `PROFONDEUR_MAX` | `MAX_DEPTH` |
| `analyse.py` | `analyse_results.py` | | `PENALITE_NOEUD` | `PENALTY_PER_NODE` |
| `affichage.py`, `schema.py` | `gpfilter/plotting.py`, `gpfilter/schematic.py` | | `GRAINE` | `SEED` |
| `verification.py` | `dense_check.py` | | `TAUX_CROISEMENT / TAUX_MUTATION` | `CROSSOVER_RATE / MUTATION_RATE` |
| `reference.py` | `butterworth_reference.py` | | `NB_ELITES, TAILLE_TOURNOI` | `N_ELITES, TOURNAMENT_SIZE` |

New: `random_search.py`, `quality_factor.py`, `gpfilter/quality.py`, `tests/`, mask presets.
Dropped: the old French-only console messages; the `reference.py` comparison with the old CSV format.

## Piste 1 — oral archives

Proposed title: *Evolutionary Synthesis of Frugal Analog Filters for Oral Heritage
Preservation and Audio Archive Restoration*.

The NCITIS engine is unchanged in structure: one series arm ZA, one shunt arm ZB,
closed-form gain, same operators. Selecting `speech_heritage` or `notch_heritage`
adds three things the paper left out.

1. **Real line termination.** Rs = 600 Ω in series with ZA (line output), RL = 10 kΩ
   in parallel with ZB (sound-card input). With Rs = 0 and RL infinite the formula
   collapses to the paper's divider, so the NCITIS runs are untouched.
2. **Two archive masks.** Speech keeps 300 Hz–3.4 kHz inside [-1, 0] dB and demands
   -30 dB at 50 Hz. Music keeps 20 Hz–15 kHz except a gap from 35 to 80 Hz, with the
   same -30 dB point at 50 Hz. Heritage masks also allow inductors up to 10 H: a deep
   notch on a 600 Ω / 10 kΩ line is only a fraction of a hertz wide unless L is large,
   and the E24 pair that still lands on 50 Hz is 5.6 H with 1.8 µF.
3. **E24 catalog.** `project_to_e24` rounds every R, L and C, then walks to a
   neighbouring catalog value if the rounded circuit misses the mask.

The speech mask does **not** ask for -30 dB from 6 kHz upward. A single ZA/ZB section
that stays inside [-1, 0] dB up to 3.4 kHz is only about -8 dB down at 6 kHz; it
reaches -30 dB near 25 kHz. The mask follows that skirt: hiss must already be falling
at 6 kHz (≤ -6 dB) and must be ≤ -30 dB from 25 kHz. A 4-leaf E24 circuit meets it
on a dense frequency grid (`reference_speech` in `gpfilter/heritage.py`). Value
mutations on these two masks are fine (±5 %, three times out of four) so the LC
product can sit on 50 Hz; paper masks keep the original [0.5, 2] step.

```bash
python run_heritage.py --no-show --seed 42 --seeds 4 --generations 80
```

Figures land in `results/heritage/speech/` and `results/heritage/notch/`: schematic,
dense response, a three-panel spectrogram (clean / hum+hiss / filtered) and, for the
notch, the spectrum of a harmonic drone. The voice is a seeded formant phrase so the
demo is rights-clear; `--wav` takes a recording instead. Metrics are SI-SDR, classical
STOI (Taal et al., 2011), hum-band rejection and hiss-band rejection.

## Limitations

Ideal components and series/parallel trees only (no bridges). The paper runs are an
unloaded divider and one low-pass mask, 10 seeds per configuration. The heritage
track adds Rs, RL and two masks, and still cannot realise a multi-section ladder:
that is why the 6 kHz hiss floor is -6 dB rather than -30 dB.
