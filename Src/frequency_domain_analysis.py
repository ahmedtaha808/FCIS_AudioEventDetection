
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class FrequencyResult:
    fs: int
    frame_s: float
    hop_s: float
    frequencies: np.ndarray
    mean_spectrum: np.ndarray
    features: dict
    event_features: list[dict]


def _next_power_of_two(n: int) -> int:
    """Return the smallest power of two >= n."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _fft_radix2(x: np.ndarray) -> np.ndarray:
    """
    Iterative radix-2 Cooley-Tukey FFT.

    The input is zero-padded to a power-of-two length. This implementation
    deliberately avoids calling numpy.fft or scipy.fft.
    """
    x = np.asarray(x, dtype=np.complex128)
    n = len(x)
    if n == 0:
        return np.array([], dtype=np.complex128)
    if n & (n - 1):
        raise ValueError("_fft_radix2 requires a power-of-two input length.")

    # Bit-reversal permutation.
    bits = n.bit_length() - 1
    indices = np.arange(n)
    reversed_indices = np.zeros(n, dtype=np.int64)
    for bit in range(bits):
        reversed_indices |= ((indices >> bit) & 1) << (bits - bit - 1)
    out = x[reversed_indices].copy()

    # Butterfly stages.
    size = 2
    while size <= n:
        half = size // 2
        angle = -2.0 * np.pi / size
        twiddle_step = np.cos(angle) + 1j * np.sin(angle)
        for start in range(0, n, size):
            twiddle = 1.0 + 0.0j
            for j in range(half):
                even = out[start + j]
                odd = twiddle * out[start + j + half]
                out[start + j] = even + odd
                out[start + j + half] = even - odd
                twiddle *= twiddle_step
        size *= 2
    return out


def _hann_window(n: int) -> np.ndarray:
    """Hann window implemented directly from its definition."""
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    i = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * i / (n - 1))


def _frame_signal(x: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    if len(x) < frame_len:
        raise ValueError("Audio is shorter than one frequency-analysis frame.")
    count = 1 + (len(x) - frame_len) // hop_len
    shape = (count, frame_len)
    strides = (x.strides[0] * hop_len, x.strides[0])
    return np.lib.stride_tricks.as_strided(
        x, shape=shape, strides=strides, writeable=False
    )


def _spectral_features(magnitude: np.ndarray, freqs: np.ndarray,
                       fs: int) -> dict:
    """Calculate spectral descriptors for one single-sided magnitude spectrum."""
    eps = 1e-12
    power = magnitude ** 2
    total_power = float(np.sum(power))
    total_mag = float(np.sum(magnitude))

    if total_power <= eps or total_mag <= eps:
        return {
            "dominant_hz": 0.0, "centroid_hz": 0.0, "bandwidth_hz": 0.0,
            "rolloff85_hz": 0.0, "flatness": 0.0,
            "low_energy_pct": 0.0, "mid_energy_pct": 0.0,
            "high_energy_pct": 0.0,
        }

    dominant_hz = float(freqs[int(np.argmax(magnitude))])
    centroid = float(np.sum(freqs * magnitude) / (total_mag + eps))
    bandwidth = float(np.sqrt(
        np.sum(((freqs - centroid) ** 2) * magnitude) / (total_mag + eps)
    ))

    cumulative = np.cumsum(power)
    roll_index = int(np.searchsorted(cumulative, 0.85 * total_power))
    rolloff = float(freqs[min(roll_index, len(freqs) - 1)])

    # Geometric mean / arithmetic mean: low for tonal spectra, higher for
    # noise-like broadband spectra. Ignore exact zeros for numerical safety.
    positive = np.maximum(magnitude, eps)
    flatness = float(np.exp(np.mean(np.log(positive))) /
                     (np.mean(positive) + eps))

    nyquist = fs / 2.0
    low_mask = (freqs >= 0) & (freqs < min(500.0, nyquist))
    mid_mask = (freqs >= 500.0) & (freqs < min(2000.0, nyquist))
    high_mask = (freqs >= 2000.0) & (freqs <= nyquist)

    low = float(np.sum(power[low_mask]) / (total_power + eps) * 100.0)
    mid = float(np.sum(power[mid_mask]) / (total_power + eps) * 100.0)
    high = float(np.sum(power[high_mask]) / (total_power + eps) * 100.0)

    return {
        "dominant_hz": dominant_hz,
        "centroid_hz": centroid,
        "bandwidth_hz": bandwidth,
        "rolloff85_hz": rolloff,
        "flatness": flatness,
        "low_energy_pct": low,
        "mid_energy_pct": mid,
        "high_energy_pct": high,
    }


def analyze_signal(x: np.ndarray, fs: int, frame_s: float = 0.050,
                   hop_s: float = 0.025,
                   events: Optional[list[tuple[int, int]]] = None) -> FrequencyResult:
    """
    Analyze frequency content of a mono signal.

    `events`, if supplied, must contain (start_frame, end_frame_exclusive)
    pairs using the same frame/hop settings as this analysis. In the project
    pipeline, call this with the events from time-domain analysis only if
    both modules use identical frame_s and hop_s.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("Expected a mono, one-dimensional audio signal.")
    if fs <= 0 or frame_s <= 0 or hop_s <= 0:
        raise ValueError("fs, frame_s and hop_s must be positive.")

    frame_len = max(2, int(round(frame_s * fs)))
    hop_len = max(1, int(round(hop_s * fs)))
    frames = _frame_signal(x, frame_len, hop_len)

    n_fft = _next_power_of_two(frame_len)
    window = _hann_window(frame_len)
    freqs = np.arange(n_fft // 2 + 1, dtype=np.float64) * fs / n_fft

    rows = []
    spectra = []
    for frame in frames:
        windowed = frame * window
        padded = np.zeros(n_fft, dtype=np.complex128)
        padded[:frame_len] = windowed
        spectrum = _fft_radix2(padded)
        magnitude = np.abs(spectrum[:n_fft // 2 + 1]) / (np.sum(window) + 1e-12)
        # Double non-DC/non-Nyquist bins to represent a one-sided amplitude spectrum.
        if len(magnitude) > 2:
            magnitude[1:-1] *= 2.0
        spectra.append(magnitude)
        rows.append(_spectral_features(magnitude, freqs, fs))

    feature_names = list(rows[0].keys())
    features = {
        "times": (np.arange(len(rows)) * hop_len + frame_len / 2) / fs,
    }
    for name in feature_names:
        features[name] = np.asarray([row[name] for row in rows], dtype=np.float64)

    mean_spectrum = np.mean(np.asarray(spectra), axis=0)

    event_features = []
    if events:
        for event_id, (start, end) in enumerate(events, 1):
            start = max(0, int(start))
            end = min(len(rows), int(end))
            if end <= start:
                continue
            summary = {"event_id": event_id}
            for name in feature_names:
                summary[name] = float(np.mean(features[name][start:end]))
            event_features.append(summary)

    return FrequencyResult(
        fs=int(fs), frame_s=float(frame_s), hop_s=float(hop_s),
        frequencies=freqs, mean_spectrum=mean_spectrum,
        features=features, event_features=event_features
    )


def format_summary(result: FrequencyResult) -> str:
    lines = ["--- Frequency-domain analysis ---"]
    lines.append(f"Sampling rate: {result.fs} Hz")
    lines.append(f"Frame / hop: {result.frame_s:.3f} s / {result.hop_s:.3f} s")
    names = [
        ("dominant_hz", "Dominant frequency (Hz)"),
        ("centroid_hz", "Spectral centroid (Hz)"),
        ("bandwidth_hz", "Spectral bandwidth (Hz)"),
        ("rolloff85_hz", "85% spectral rolloff (Hz)"),
        ("flatness", "Spectral flatness"),
        ("low_energy_pct", "Low-band energy (%)"),
        ("mid_energy_pct", "Mid-band energy (%)"),
        ("high_energy_pct", "High-band energy (%)"),
    ]
    lines.append("\nWhole-recording mean features:")
    for key, label in names:
        lines.append(f"{label:>27}: {np.mean(result.features[key]):.4f}")

    if result.event_features:
        lines.append("\nPer-event mean features:")
        for row in result.event_features:
            lines.append(
                f"Event {row['event_id']}: centroid={row['centroid_hz']:.1f} Hz, "
                f"flatness={row['flatness']:.3f}, "
                f"low/mid/high={row['low_energy_pct']:.1f}/"
                f"{row['mid_energy_pct']:.1f}/{row['high_energy_pct']:.1f}%"
            )
    return "\n".join(lines)


def make_figure(result: FrequencyResult):
    """Return a figure; does not display it."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    axes[0].plot(result.frequencies, 20 * np.log10(
        np.maximum(result.mean_spectrum, 1e-12)))
    axes[0].set_title("Mean one-sided magnitude spectrum")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].grid(True, alpha=0.25)

    times = result.features["times"]
    axes[1].plot(times, result.features["centroid_hz"], label="Centroid")
    axes[1].plot(times, result.features["rolloff85_hz"], label="85% rolloff")
    axes[1].set_title("Spectral features over time")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    return fig


def save_results(result: FrequencyResult, out_dir, stem: str, fig=None) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    csv_path = out_dir / f"{stem}_frequency_features.csv"
    names = [k for k in result.features if k != "times"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time_s", *names])
        for i, t in enumerate(result.features["times"]):
            writer.writerow([float(t), *[float(result.features[k][i]) for k in names]])
    saved.append(csv_path)

    if result.event_features:
        event_path = out_dir / f"{stem}_frequency_event_summary.csv"
        with open(event_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(result.event_features[0]))
            writer.writeheader()
            writer.writerows(result.event_features)
        saved.append(event_path)

    fig = fig or make_figure(result)
    png_path = out_dir / f"{stem}_frequency_plot.png"
    fig.savefig(png_path, dpi=130)
    saved.append(png_path)
    return saved
