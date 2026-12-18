"""Piste 1 — evolve frugal RLC filters for oral-archive restoration.

Two masks (see gpfilter.config):
  speech_heritage   voice band, 50 Hz hum rejection, tape-hiss rolloff
  notch_heritage    20 Hz-15 kHz kept, narrow 50 Hz notch

Usage:
  python run_heritage.py --no-show
  python run_heritage.py --no-show --seed 42 --seeds 4 --generations 80
  python run_heritage.py --no-show --wav path/to/public-domain.wav
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from gpfilter import config, evolution, heritage, plotting, schematic
from gpfilter.circuit import gain_curve
from gpfilter.e24 import project_to_e24
from gpfilter.fitness import mask_error
from gpfilter.tree import to_text


def _dense_error(tree_a, tree_b):
    freqs = np.unique(np.append(
        np.logspace(np.log10(config.F_MIN), np.log10(config.F_MAX), 2000), 50.0))
    _f, gain = gain_curve(tree_a, tree_b, freqs)
    return mask_error(freqs, gain)


def _dense_response(folder, evolved, discretised):
    freqs = np.unique(np.append(
        np.logspace(np.log10(config.F_MIN), np.log10(config.F_MAX), 2000), 50.0))
    fig, ax = plt.subplots(figsize=(9, 5))
    plotting.draw_mask(ax)
    for trees, label in ((evolved, "Evolved"), (discretised, "E24")):
        f, gain = gain_curve(*trees, freqs)
        plotting.plot_response(ax, f, gain, label)
    plotting.finish_axes(ax, "Heritage mask and the synthesised response")
    fig.tight_layout()
    fig.savefig(f"{folder}/response_dense.png", dpi=150)
    plt.close(fig)


def _run_mask(name, seeds, generations, folder):
    """Try each seed. Keep the run whose E24 circuit has the lowest dense-grid error."""
    os.makedirs(folder, exist_ok=True)
    chosen = None
    with config.override(MASK_NAME=name):
        for seed in seeds:
            history = evolution.run(seed=seed, n_generations=generations,
                                    stop_on_success=False, verbose=False)
            best = history["best"]
            discretised = project_to_e24(best.tree_a, best.tree_b)
            discretised["dense_error"] = _dense_error(discretised["tree_a"], discretised["tree_b"])
            evolved_dense = _dense_error(best.tree_a, best.tree_b)
            print(f"{name} seed {seed}: grid error {best.error:.3f} "
                  f"(dense {evolved_dense:.3f}), E24 error {discretised['error']:.3f} "
                  f"(dense {discretised['dense_error']:.3f}), nodes {best.n_nodes}")
            if chosen is None or discretised["dense_error"] < chosen[1]["dense_error"]:
                chosen = (history, discretised, evolved_dense)
            if discretised["meets_mask"] and discretised["dense_error"] < 0.5:
                break
        history, discretised, evolved_dense = chosen
        best = history["best"]
        print(f"  kept seed {history['seed']}")
        print(f"  A: {to_text(best.tree_a)}\n  B: {to_text(best.tree_b)}")
        print(f"  E24 A: {to_text(discretised['tree_a'])}\n  E24 B: {to_text(discretised['tree_b'])}")

        evolution.save(history, folder)
        plotting.save_run_figures(history, folder)
        schematic.draw_circuit(
            best.tree_a, best.tree_b,
            f"{name}: evolved (error {best.error:.2f}, {best.n_nodes} nodes)",
        ).savefig(f"{folder}/schematic_evolved.png", dpi=150)
        plt.close("all")
        schematic.draw_circuit(
            discretised["tree_a"], discretised["tree_b"],
            f"{name}: E24 (grid error {discretised['error']:.2f})",
        ).savefig(f"{folder}/schematic_e24.png", dpi=150)
        plt.close("all")
        _dense_response(folder, (best.tree_a, best.tree_b),
                        (discretised["tree_a"], discretised["tree_b"]))
        with open(f"{folder}/e24.txt", "w", encoding="utf-8") as handle:
            handle.write(f"seed: {history['seed']}\n")
            handle.write(f"snapped_error: {discretised['snapped_error']:.6f}\n")
            handle.write(f"error: {discretised['error']:.6f}\n")
            handle.write(f"dense_error: {discretised['dense_error']:.6f}\n")
            handle.write(f"evolved_dense_error: {evolved_dense:.6f}\n")
            handle.write(f"meets_mask: {discretised['meets_mask']}\n")
            handle.write(f"A: {to_text(discretised['tree_a'], 8)}\n")
            handle.write(f"B: {to_text(discretised['tree_b'], 8)}\n")
        return history, discretised, evolved_dense


def _audio_circuit(history, discretised, evolved_dense):
    """Use the E24 circuit when its dense-grid error is the lower one."""
    evolved = (history["best"].tree_a, history["best"].tree_b)
    e24 = (discretised["tree_a"], discretised["tree_b"])
    if discretised["dense_error"] <= evolved_dense:
        return e24, "E24"
    return evolved, "evolved"


def _speech_demo(history, discretised, evolved_dense, folder, wav_path):
    if wav_path:
        clean, sample_rate = heritage.read_wav(wav_path)
        source = wav_path
    else:
        sample_rate = 16000
        clean = heritage.synthesize_voice(sample_rate=sample_rate, seed=1)
        source = "synthesised formant vowels (rights-clear, seeded)"
    degraded = heritage.degrade(clean, sample_rate, seed=1)
    trees, which = _audio_circuit(history, discretised, evolved_dense)
    restored = heritage.apply_circuit(*trees, degraded, sample_rate)
    print(f"  speech audio uses the {which} circuit")
    metrics = heritage.restoration_metrics(clean, degraded, restored, sample_rate)
    heritage.write_wav(f"{folder}/clean.wav", clean, sample_rate)
    heritage.write_wav(f"{folder}/degraded.wav", degraded, sample_rate)
    heritage.write_wav(f"{folder}/restored.wav", restored, sample_rate)
    heritage.spectrogram_figure(
        clean, degraded, restored, sample_rate, metrics,
        "Oral archive: hum and tape hiss through the evolved filter",
    ).savefig(f"{folder}/spectrogram.png", dpi=150)
    plt.close("all")
    return source, metrics, which


def _notch_demo(history, discretised, evolved_dense, folder):
    sample_rate = 16000
    clean, degraded = heritage.music_drone(sample_rate=sample_rate)
    trees, which = _audio_circuit(history, discretised, evolved_dense)
    restored = heritage.apply_circuit(*trees, degraded, sample_rate)
    print(f"  notch audio uses the {which} circuit")
    heritage.notch_spectrum_figure(clean, degraded, restored, sample_rate
                                   ).savefig(f"{folder}/spectrum_notch.png", dpi=150)
    plt.close("all")
    hum = (heritage.band_power_db(degraded, sample_rate, 45, 55)
           - heritage.band_power_db(restored, sample_rate, 45, 55))
    return {"hum_rejection_db": hum}, which


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--seeds", type=int, default=4, help="how many seeds to try, starting at --seed")
    parser.add_argument("--generations", type=int, default=80)
    parser.add_argument("--out", default="results/heritage")
    parser.add_argument("--wav", default=None, help="rights-clear recording; else a synthesised voice")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")

    seeds = [args.seed + offset for offset in range(args.seeds)]
    speech_dir = os.path.join(args.out, "speech")
    notch_dir = os.path.join(args.out, "notch")
    speech_history, speech_e24, speech_dense = _run_mask(
        "speech_heritage", seeds, args.generations, speech_dir)
    notch_history, notch_e24, notch_dense = _run_mask(
        "notch_heritage", seeds, args.generations, notch_dir)
    with config.override(MASK_NAME="speech_heritage"):
        source, speech_metrics, speech_which = _speech_demo(
            speech_history, speech_e24, speech_dense, speech_dir, args.wav)
    with config.override(MASK_NAME="notch_heritage"):
        notch_metrics, notch_which = _notch_demo(
            notch_history, notch_e24, notch_dense, notch_dir)

    report = os.path.join(args.out, "report.txt")
    with open(report, "w", encoding="utf-8") as handle:
        handle.write("Piste 1 — frugal analog filters for oral archives\n")
        handle.write(f"voice source: {source}\n")
        handle.write(f"speech seed: {speech_history['seed']} | audio circuit: {speech_which}\n")
        handle.write(f"speech E24 meets test grid: {speech_e24['meets_mask']} "
                     f"(error {speech_e24['error']:.4f}, dense {speech_e24['dense_error']:.4f})\n")
        handle.write(f"notch seed: {notch_history['seed']} | audio circuit: {notch_which}\n")
        handle.write(f"notch E24 meets test grid: {notch_e24['meets_mask']} "
                     f"(error {notch_e24['error']:.4f}, dense {notch_e24['dense_error']:.4f})\n")
        for key, value in speech_metrics.items():
            handle.write(f"speech {key}: {value:.4f}\n")
        handle.write(f"notch hum_rejection_db: {notch_metrics['hum_rejection_db']:.4f}\n")
    print(f"\nWrote {report}")
    for key, value in speech_metrics.items():
        print(f"  {key}: {value:.2f}")
    print(f"  notch hum rejection: {notch_metrics['hum_rejection_db']:.1f} dB")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
