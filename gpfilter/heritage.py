"""Oral-archive demo: degrade a voice, filter it with H(jw), score the result.

The clean voice is synthesised (seeded formant phrase) so the repository stays
rights-clear and reproducible. ``--wav`` on ``run_heritage.py`` replaces it
with a recording. STOI follows Taal et al. (IEEE TASLP, 2011): 10 kHz,
15 third-octave bands, 30-frame segments, classical (not extended) score.
Resampling is an FFT resampler, so the third digit can differ from pystoi.
"""
import math
import wave

import matplotlib.pyplot as plt
import numpy as np

from .circuit import transfer
from .tree import Node

# ---------------------------------------------------------------- reference circuits
# E24 parts that meet the heritage masks. They document feasibility; the
# evolution is what proposes a circuit, these are only the existence proof.


def reference_speech():
    """Series 50 Hz trap, series inductor, shunt capacitor. Four E24 parts."""
    notch = Node("PARALLEL", left=Node("L", value=5.6), right=Node("C", value=1.8e-6))
    tree_a = Node("SERIES", left=notch, right=Node("L", value=24e-3))
    return tree_a, Node("C", value=82e-9)


def reference_notch():
    """Parallel LC in series, resistor to ground. Three E24 parts."""
    tree_a = Node("PARALLEL", left=Node("L", value=5.6), right=Node("C", value=1.8e-6))
    return tree_a, Node("R", value=100e3)


# ---------------------------------------------------------------- synthesis and I/O
VOWELS = (
    ((700, 80), (1200, 90), (2500, 150)),    # /a/
    ((300, 60), (2200, 100), (3000, 160)),   # /i/
    ((350, 70), (800, 80), (2200, 140)),     # /u/
)


def synthesize_voice(duration=3.6, sample_rate=16000, f0=125.0, seed=1):
    """Three sung vowels. Formant bars stay visible on a spectrogram."""
    n = int(duration * sample_rate)
    t = np.arange(n) / sample_rate
    voice = np.zeros(n)
    edges = np.linspace(0, n, len(VOWELS) + 1, dtype=int)
    for index, formants in enumerate(VOWELS):
        start, stop = int(edges[index]), int(edges[index + 1])
        segment = t[start:stop]
        tone = np.zeros(segment.shape)
        for harmonic in range(1, 48):
            frequency = harmonic * f0
            if frequency > 4500:
                break
            weight = sum(math.exp(-((frequency - centre) / width) ** 2)
                         for centre, width in formants)
            tone += (weight / harmonic) * np.sin(2 * math.pi * frequency * segment)
        ramp = np.hanning(len(tone))
        voice[start:stop] = tone * ramp
    voice *= 0.2 / (np.max(np.abs(voice)) + 1e-12)
    return voice


def read_wav(path):
    """Mono float waveform in [-1, 1] and its sample rate."""
    with wave.open(path, "rb") as handle:
        sample_rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(float) / 32768.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(float) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width: {width}")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(data), sample_rate


def write_wav(path, signal, sample_rate):
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())


def degrade(clean, sample_rate, hum_hz=50.0, hum_ratio=0.9, hiss_ratio=0.35,
            hiss_hz=6000.0, seed=1):
    """Add a mains hum and high-frequency hiss. Ratios are RMS relative to ``clean``."""
    rng = np.random.default_rng(seed)
    t = np.arange(len(clean)) / sample_rate
    speech_rms = np.sqrt(np.mean(clean ** 2)) + 1e-12

    hum = np.sin(2 * math.pi * hum_hz * t)
    hum *= hum_ratio * speech_rms / (np.sqrt(np.mean(hum ** 2)) + 1e-12)

    noise = rng.normal(size=len(clean))
    spectrum = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(len(clean), 1.0 / sample_rate)
    spectrum[freqs < hiss_hz] = 0
    hiss = np.fft.irfft(spectrum, n=len(clean))
    hiss *= hiss_ratio * speech_rms / (np.sqrt(np.mean(hiss ** 2)) + 1e-12)
    return clean + hum + hiss


def music_drone(sample_rate=16000, duration=2.0, f0=82.4):
    """Harmonic drone plus a 50 Hz hum, for the notch demonstration."""
    t = np.arange(int(duration * sample_rate)) / sample_rate
    tone = np.zeros_like(t)
    for harmonic in range(1, 50):
        frequency = harmonic * f0
        if frequency > 5000:
            break
        tone += (1.0 / harmonic) * np.sin(2 * math.pi * frequency * t)
    tone *= 0.2 / (np.max(np.abs(tone)) + 1e-12)
    hum = 0.15 * np.sin(2 * math.pi * 50.0 * t)
    return tone, tone + hum


def apply_circuit(tree_a, tree_b, signal, sample_rate):
    """Filter ``signal`` by the circuit's H(jw), including Rs and RL."""
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(len(signal), 1.0 / sample_rate)
    response = transfer(tree_a, tree_b, freqs)
    response = np.nan_to_num(response, nan=0.0, posinf=0.0, neginf=0.0)
    if len(response) > 1 and freqs[0] == 0.0:
        response[0] = response[1]
    restored = np.fft.irfft(spectrum * response, n=len(signal))
    return np.real(restored)


# ---------------------------------------------------------------- metrics
def band_power_db(signal, sample_rate, f_low, f_high):
    """Power in ``[f_low, f_high]`` (dB, unnormalised, comparable across signals)."""
    window = np.hanning(len(signal))
    spectrum = np.fft.rfft(signal * window)
    freqs = np.fft.rfftfreq(len(signal), 1.0 / sample_rate)
    zone = (freqs >= f_low) & (freqs <= f_high)
    power = np.sum(np.abs(spectrum[zone]) ** 2)
    return 10 * np.log10(power + 1e-20)


def align(reference, estimate, max_lag):
    """Shift ``estimate`` so it lines up with ``reference``. Returns the lag too.

    Positive lag means ``estimate`` was late and has been advanced.
    """
    n = min(len(reference), len(estimate))
    reference = np.asarray(reference[:n], dtype=float)
    estimate = np.asarray(estimate[:n], dtype=float)
    reference = reference - np.mean(reference)
    estimate = estimate - np.mean(estimate)
    correlation = np.correlate(reference, estimate, mode="full")
    lags = np.arange(-len(estimate) + 1, len(reference))
    correlation[np.abs(lags) > max_lag] = -np.inf
    # np.correlate's sign is opposite the delay of ``estimate``, so flip it.
    lag = -int(lags[int(np.argmax(correlation))])
    if lag > 0:
        shifted = np.concatenate([estimate[lag:], np.zeros(lag)])
    elif lag < 0:
        shifted = np.concatenate([np.zeros(-lag), estimate[:lag]])
    else:
        shifted = estimate
    return shifted, lag


def si_sdr(reference, estimate, max_lag=None):
    """Scale-invariant signal-to-distortion ratio (dB), after delay alignment."""
    n = min(len(reference), len(estimate))
    reference = np.asarray(reference[:n], dtype=float)
    estimate = np.asarray(estimate[:n], dtype=float)
    if max_lag is None:
        max_lag = n
    estimate, _lag = align(reference, estimate, max_lag)
    reference = reference - np.mean(reference)
    estimate = estimate - np.mean(estimate)
    scale = np.dot(estimate, reference) / (np.dot(reference, reference) + 1e-20)
    target = scale * reference
    noise = estimate - target
    return float(10 * np.log10((np.sum(target ** 2) + 1e-20) / (np.sum(noise ** 2) + 1e-20)))


# Classical STOI (Taal et al., 2011). Constants match the published algorithm.
_STOI_FS = 10000
_STOI_FRAME = 256
_STOI_FFT = 512
_STOI_BANDS = 15
_STOI_MIN_HZ = 150
_STOI_N = 30
_STOI_BETA = -15.0
_STOI_DYN = 40
_EPS = np.finfo(float).eps


def _third_octave(fs, nfft, n_bands, min_freq):
    freqs = np.linspace(0, fs, nfft + 1)[: nfft // 2 + 1]
    k = np.arange(n_bands, dtype=float)
    low = min_freq * np.power(2.0, (2 * k - 1) / 6)
    high = min_freq * np.power(2.0, (2 * k + 1) / 6)
    matrix = np.zeros((n_bands, len(freqs)))
    for index in range(n_bands):
        start = int(np.argmin((freqs - low[index]) ** 2))
        stop = int(np.argmin((freqs - high[index]) ** 2))
        matrix[index, start:stop] = 1
    return matrix


_STOI_BANDS_MATRIX = _third_octave(_STOI_FS, _STOI_FFT, _STOI_BANDS, _STOI_MIN_HZ)


def _resample(signal, sample_rate, target_rate):
    if sample_rate == target_rate:
        return np.asarray(signal, dtype=float)
    n_out = int(round(len(signal) * target_rate / sample_rate))
    spectrum = np.fft.rfft(signal)
    out = np.zeros(n_out // 2 + 1, dtype=complex)
    n_copy = min(len(spectrum), len(out))
    out[:n_copy] = spectrum[:n_copy]
    restored = np.fft.irfft(out, n=n_out)
    return np.real(restored) * (n_out / len(signal))


def _hann(length):
    return np.hanning(length + 2)[1:-1]


def _overlap_add(frames, hop):
    n_frames, frame_len = frames.shape
    length = (n_frames - 1) * hop + frame_len
    output = np.zeros(length)
    for index in range(n_frames):
        start = index * hop
        output[start:start + frame_len] += frames[index]
    return output


def _drop_silence(clean, processed, frame_len, hop, dyn_range):
    window = _hann(frame_len)
    starts = range(0, len(clean) - frame_len, hop)
    clean_frames = np.array([window * clean[i:i + frame_len] for i in starts])
    processed_frames = np.array([window * processed[i:i + frame_len] for i in starts])
    if len(clean_frames) == 0:
        return clean, processed
    energy = 20 * np.log10(np.linalg.norm(clean_frames, axis=1) + _EPS)
    keep = (np.max(energy) - dyn_range - energy) < 0
    if not np.any(keep):
        return clean, processed
    return _overlap_add(clean_frames[keep], hop), _overlap_add(processed_frames[keep], hop)


def _stft_matrix(signal):
    window = _hann(_STOI_FRAME)
    hop = _STOI_FRAME // 2
    frames = [np.fft.rfft(window * signal[i:i + _STOI_FRAME], n=_STOI_FFT)
              for i in range(0, len(signal) - _STOI_FRAME, hop)]
    if not frames:
        return np.zeros((_STOI_FFT // 2 + 1, 0))
    return np.array(frames).T


def stoi(clean, processed, sample_rate):
    """Short-time objective intelligibility in about [0, 1]. Higher is clearer."""
    if len(clean) != len(processed):
        raise ValueError("clean and processed must have the same length")
    clean = _resample(clean, sample_rate, _STOI_FS)
    processed = _resample(processed, sample_rate, _STOI_FS)
    clean, processed = _drop_silence(clean, processed, _STOI_FRAME, _STOI_FRAME // 2, _STOI_DYN)
    clean_spec = _stft_matrix(clean)
    processed_spec = _stft_matrix(processed)
    if clean_spec.shape[1] < _STOI_N:
        return 1e-5
    clean_bands = np.sqrt(_STOI_BANDS_MATRIX @ np.abs(clean_spec) ** 2)
    processed_bands = np.sqrt(_STOI_BANDS_MATRIX @ np.abs(processed_spec) ** 2)
    clean_seg = np.stack([clean_bands[:, m - _STOI_N:m]
                          for m in range(_STOI_N, clean_bands.shape[1] + 1)], axis=0)
    processed_seg = np.stack([processed_bands[:, m - _STOI_N:m]
                              for m in range(_STOI_N, processed_bands.shape[1] + 1)], axis=0)
    scale = (np.linalg.norm(clean_seg, axis=2, keepdims=True)
             / (np.linalg.norm(processed_seg, axis=2, keepdims=True) + _EPS))
    clipped = np.minimum(processed_seg * scale, clean_seg * (1 + 10 ** (-_STOI_BETA / 20)))
    clipped = clipped - np.mean(clipped, axis=2, keepdims=True)
    clean_seg = clean_seg - np.mean(clean_seg, axis=2, keepdims=True)
    clipped /= np.linalg.norm(clipped, axis=2, keepdims=True) + _EPS
    clean_seg /= np.linalg.norm(clean_seg, axis=2, keepdims=True) + _EPS
    return float(np.sum(clipped * clean_seg) / (clean_seg.shape[0] * clean_seg.shape[1]))


def restoration_metrics(clean, degraded, restored, sample_rate):
    """SI-SDR, STOI, hum rejection and hiss rejection."""
    lag = int(0.05 * sample_rate)
    return {
        "si_sdr_degraded_db": si_sdr(clean, degraded, max_lag=lag),
        "si_sdr_restored_db": si_sdr(clean, restored, max_lag=lag),
        "stoi_degraded": stoi(clean, degraded, sample_rate),
        "stoi_restored": stoi(clean, restored, sample_rate),
        "hum_rejection_db": (band_power_db(degraded, sample_rate, 45, 55)
                             - band_power_db(restored, sample_rate, 45, 55)),
        "hiss_rejection_db": (band_power_db(degraded, sample_rate, 6000, 7800)
                              - band_power_db(restored, sample_rate, 6000, 7800)),
    }


# ---------------------------------------------------------------- figures
def _spectrogram_db(signal, sample_rate, nfft=2048, hop=512):
    window = np.hanning(nfft)
    columns = []
    for start in range(0, len(signal) - nfft, hop):
        columns.append(np.abs(np.fft.rfft(window * signal[start:start + nfft])))
    magnitude = np.array(columns).T
    return 20 * np.log10(magnitude + 1e-12)


def spectrogram_figure(clean, degraded, restored, sample_rate, metrics, title):
    """Three spectrograms on one colour scale: clean, degraded, restored."""
    panels = (("Clean reference", clean), ("Degraded (50 Hz hum + tape hiss)", degraded),
              ("After the RLC filter", restored))
    nfft, hop = 2048, 512
    specs = [_spectrogram_db(signal, sample_rate, nfft=nfft, hop=hop) for _, signal in panels]
    peak = max(float(spec.max()) for spec in specs)
    specs = [spec - peak for spec in specs]
    vmin, vmax = -80.0, 0.0
    freqs = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True, layout="constrained")
    image = None
    for ax, (name, _signal), spec in zip(axes, panels, specs):
        times = np.arange(spec.shape[1]) * hop / sample_rate
        image = ax.pcolormesh(times, freqs, spec, shading="auto", cmap="magma",
                              vmin=vmin, vmax=vmax)
        ax.set_ylim(0, 8000)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz)")
    fig.colorbar(image, ax=axes, fraction=0.02, pad=0.02, label="Level (dB re. peak)")
    fig.suptitle(
        f"{title}\nSTOI {metrics['stoi_degraded']:.2f} to {metrics['stoi_restored']:.2f}"
        f"   |   hum {metrics['hum_rejection_db']:.0f} dB down"
        f"   |   hiss {metrics['hiss_rejection_db']:.0f} dB down",
        fontsize=11)
    return fig


def notch_spectrum_figure(clean, degraded, restored, sample_rate):
    """Magnitude spectrum of a drone: the 50 Hz line goes, the harmonics stay."""
    def db(signal):
        window = np.hanning(len(signal))
        spectrum = np.abs(np.fft.rfft(signal * window))
        freqs = np.fft.rfftfreq(len(signal), 1.0 / sample_rate)
        return freqs, 20 * np.log10(spectrum + 1e-12)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for signal, label in ((degraded, "With 50 Hz hum"), (restored, "After the notch")):
        freqs, level = db(signal)
        ax.semilogx(freqs, level, label=label, linewidth=1.6)
    freqs, level = db(clean)
    ax.semilogx(freqs, level, label="Drone alone", linewidth=1.0, color="0.6")
    ax.axvline(50, color="red", linewidth=1.0, alpha=0.7, label="50 Hz")
    ax.set_xlim(20, 5000)
    ax.set_ylim(-80, 5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Level (dB)")
    ax.set_title("Traditional-music notch: harmonics kept, mains line removed")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig
