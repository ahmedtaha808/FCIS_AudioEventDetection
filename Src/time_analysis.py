"""
Time-domain analysis for the smart-room audio project.

This module has no side effects: it never opens windows, never reads
command-line arguments and never hard-codes file paths. Other parts of the
project (main.py, gui.py, frequency_domain_analysis.py, ...) call it.

Typical use:
    import time_analysis as tda

    cfg = tda.TimeConfig()                       # defaults, change what you need
    x, fs = tda.load_audio("Dataset/room.wav", cfg.target_sr)
    result = tda.analyze_signal(x, fs, cfg)

    print(tda.format_summary(result))
    fig = tda.make_figure(result)                # matplotlib Figure (not shown)
    tda.save_results(result, "Output", "room")   # CSV + PNG

`result.signal` is the preprocessed signal, so the frequency-domain and
pattern-analysis modules can reuse it instead of repeating the cleaning.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import percentile_filter
from scipy.signal import (butter, detrend, find_peaks, hilbert, resample_poly,
                          sosfiltfilt)
from scipy.stats import kurtosis, skew


# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
@dataclass
class TimeConfig:
    """All tunable settings in one place (a GUI can edit these directly)."""

    # preprocessing
    target_sr: Optional[int] = 16000      # resample to this rate; None = keep original
    highpass_hz: Optional[float] = 60.0   # remove rumble / drift; None = off

    # framing
    frame_s: float = 0.050                # frame length (seconds)
    hop_s: float = 0.025                  # step between frames (seconds)

    # event detection
    on_margin_db: float = 18.0
    off_margin_db: float = 12.0
    floor_percentile: float = 25.0
    adaptive_floor_s: Optional[float] = 5.0
    merge_gap_s: float = 0.60
    min_event_s: float = 0.25
    # drop events shorter than this

    # rhythm check
    max_lag_s: float = 10.0               # autocorrelation range


# ----------------------------------------------------------------------
# RESULT CONTAINER
# ----------------------------------------------------------------------
@dataclass
class TimeResult:
    signal: np.ndarray                    # preprocessed mono signal
    fs: int                               # sampling rate of `signal`
    config: TimeConfig
    stats: dict                           # whole-file statistics
    features: dict                        # frame-wise features (see frame_features)
    envelope: np.ndarray                  # smoothed Hilbert envelope
    floor_db: np.ndarray                  # background level per frame
    threshold_db: np.ndarray              # event-start threshold per frame
    events: List[Tuple[int, int]]         # (start_frame, end_frame_exclusive)
    event_table: List[dict] = field(default_factory=list)  # one dict per event
    rhythm_lags: Optional[np.ndarray] = None
    rhythm_ac: Optional[np.ndarray] = None
    rhythm_peaks: Optional[np.ndarray] = None

    @property
    def rhythm_period_s(self) -> Optional[float]:
        """Shortest repetition period found, or None."""
        if self.rhythm_peaks is None or len(self.rhythm_peaks) == 0:
            return None
        return float(self.rhythm_lags[self.rhythm_peaks[0]])


# ----------------------------------------------------------------------
# 1. LOADING
# ----------------------------------------------------------------------
def load_audio(path, target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """Load an audio file as a mono float64 array. Returns (signal, fs).

    Tries librosa first (WAV, MP3, FLAC, OGG ...), then soundfile, and finally
    SciPy's WAV reader. SciPy can read WAV only, so an MP3 needs librosa or
    soundfile installed:  pip install librosa
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    ext = path.suffix.lower()

    try:
        import librosa
        x, fs = librosa.load(str(path), sr=None, mono=True)
    except ImportError:
        try:
            import soundfile as sf
            x, fs = sf.read(str(path), dtype="float64", always_2d=False)
            if x.ndim > 1:
                x = x.mean(axis=1)
        except ImportError:
            if ext != ".wav":
                raise RuntimeError(
                    f"Cannot read '{ext}' files because librosa is not installed "
                    f"(the built-in fallback reads WAV only).\n"
                    f"Fix: run  pip install librosa  in the project's virtual "
                    f"environment, or convert the file to .wav."
                ) from None
            from scipy.io import wavfile
            fs, x = wavfile.read(str(path))
            if np.issubdtype(x.dtype, np.integer):
                x = x.astype(np.float64) / np.iinfo(x.dtype).max
            if x.ndim > 1:
                x = x.mean(axis=1)

    x = np.asarray(x, dtype=np.float64)
    if target_sr and fs != target_sr:
        g = np.gcd(int(fs), int(target_sr))
        x = resample_poly(x, int(target_sr) // g, int(fs) // g)
        fs = int(target_sr)
    return x, int(fs)


# ----------------------------------------------------------------------
# 2. PREPROCESSING
# ----------------------------------------------------------------------
def preprocess(x: np.ndarray, fs: int, highpass_hz: Optional[float] = None) -> np.ndarray:
    """Detrend, optional zero-phase high-pass, peak-normalize."""
    x = detrend(x, type="linear")
    if highpass_hz:
        sos = butter(4, highpass_hz, btype="high", fs=fs, output="sos")
        x = sosfiltfilt(sos, x)
    peak = np.max(np.abs(x))
    return x / peak if peak > 0 else x


# ----------------------------------------------------------------------
# 3. GLOBAL STATISTICS
# ----------------------------------------------------------------------
def global_stats(x: np.ndarray, fs: int) -> dict:
    return {
        "duration_s": len(x) / fs,
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "rms": float(np.sqrt(np.mean(x ** 2))),
        "peak_to_peak": float(np.ptp(x)),
        "skewness": float(skew(x)),
        "kurtosis": float(kurtosis(x)),
        "clipping_pct": float(np.mean(np.abs(x) > 0.99) * 100),
    }


# ----------------------------------------------------------------------
# 4. FRAME-WISE FEATURES
# ----------------------------------------------------------------------
def frame_features(x: np.ndarray, fs: int, frame_s: float, hop_s: float) -> dict:
    """Per-frame features. Keys: times, rms, rms_db, energy, zcr, p2p, kurt."""
    frame = int(frame_s * fs)
    hop = int(hop_s * fs)
    if len(x) < frame:
        raise ValueError("Audio is shorter than one analysis frame.")
    frames = sliding_window_view(x, frame)[::hop]

    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    energy = np.sum(frames ** 2, axis=1)
    zcr = np.mean(np.abs(np.diff(np.sign(frames), axis=1)), axis=1) / 2
    p2p = np.ptp(frames, axis=1)
    kurt = np.nan_to_num(kurtosis(frames, axis=1))
    rms_db = 20 * np.log10(np.maximum(rms, 1e-10))
    times = (np.arange(len(rms)) * hop + frame / 2) / fs

    return dict(times=times, rms=rms, rms_db=rms_db, energy=energy,
                zcr=zcr, p2p=p2p, kurt=kurt)


def smooth_envelope(x: np.ndarray, fs: int, cutoff_hz: float = 20.0) -> np.ndarray:
    env = np.abs(hilbert(x))
    sos = butter(2, cutoff_hz, btype="low", fs=fs, output="sos")
    return np.maximum(sosfiltfilt(sos, env), 0)


# ----------------------------------------------------------------------
# 5. EVENT DETECTION
# ----------------------------------------------------------------------
def estimate_noise_floor(level_db: np.ndarray, cfg: TimeConfig) -> np.ndarray:
    """Background level in dB: moving percentile, or one fixed value."""
    if cfg.adaptive_floor_s:
        size = max(3, int(cfg.adaptive_floor_s / cfg.hop_s))
        return percentile_filter(level_db, cfg.floor_percentile, size=size, mode="nearest")
    return np.full_like(level_db, np.percentile(level_db, cfg.floor_percentile))


def detect_events(level_db: np.ndarray, floor_db: np.ndarray, cfg: TimeConfig):
    """Hysteresis threshold -> merge close events -> drop short ones.

    Returns (events, on_threshold) where events is a list of
    (start_frame, end_frame_exclusive).
    """
    on_thr = floor_db + cfg.on_margin_db
    off_thr = floor_db + cfg.off_margin_db

    active = np.zeros(len(level_db), dtype=bool)
    state = False
    for i, v in enumerate(level_db):
        if not state and v > on_thr[i]:
            state = True
        elif state and v < off_thr[i]:
            state = False
        active[i] = state

    padded = np.concatenate([[0], active.astype(int), [0]])
    d = np.diff(padded)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]

    merged: List[List[int]] = []
    gap = int(cfg.merge_gap_s / cfg.hop_s)
    for s, e in zip(starts, ends):
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = int(e)
        else:
            merged.append([int(s), int(e)])

    min_len = max(1, int(cfg.min_event_s / cfg.hop_s))
    events = [(s, e) for s, e in merged if e - s >= min_len]
    return events, on_thr


def describe_events(events, feats: dict, x: np.ndarray, fs: int) -> List[dict]:
    """One dictionary per event: timing, level, ZCR, kurtosis, crest factor."""
    rows = []
    for k, (s, e) in enumerate(events, 1):
        t0, t1 = feats["times"][s], feats["times"][e - 1]
        seg = x[int(t0 * fs): int(t1 * fs) + 1]
        i_pk = s + int(np.argmax(feats["rms_db"][s:e]))
        rms_seg = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0.0
        rows.append({
            "id": k,
            "start_s": round(float(t0), 3),
            "end_s": round(float(t1), 3),
            "duration_s": round(float(t1 - t0), 3),
            "peak_time_s": round(float(feats["times"][i_pk]), 3),
            "peak_db": round(float(feats["rms_db"][i_pk]), 1),
            "mean_rms": round(float(np.mean(feats["rms"][s:e])), 4),
            "mean_zcr": round(float(np.mean(feats["zcr"][s:e])), 4),
            "kurtosis": round(float(kurtosis(seg)) if len(seg) > 3 else 0.0, 2),
            "crest_factor": round(float(np.max(np.abs(seg)) / (rms_seg + 1e-12)) if len(seg) else 0.0, 2),
        })
    return rows


# ----------------------------------------------------------------------
# 6. RHYTHM CHECK
# ----------------------------------------------------------------------
def rhythm(rms: np.ndarray, hop_s: float, max_lag_s: float):
    """Autocorrelation of the level curve. Returns (lags_s, ac, peak_indices)."""
    r = rms - rms.mean()
    ac = np.correlate(r, r, mode="full")[len(r) - 1:]
    ac = ac / ac[0] if ac[0] > 0 else ac
    n = min(len(ac), int(max_lag_s / hop_s))
    ac = ac[:n]
    lags = np.arange(n) * hop_s
    peaks, _ = find_peaks(ac, height=0.2, prominence=0.1,
                          distance=max(1, int(0.2 / hop_s)))
    return lags, ac, peaks


# ----------------------------------------------------------------------
# 7. MAIN ENTRY POINTS
# ----------------------------------------------------------------------
def analyze_signal(x: np.ndarray, fs: int, cfg: Optional[TimeConfig] = None) -> TimeResult:
    """Run the full time-domain analysis on an already-loaded signal."""
    cfg = cfg or TimeConfig()

    x = preprocess(np.asarray(x, dtype=np.float64), fs, cfg.highpass_hz)
    stats = global_stats(x, fs)
    feats = frame_features(x, fs, cfg.frame_s, cfg.hop_s)
    env = smooth_envelope(x, fs)

    floor_db = estimate_noise_floor(feats["rms_db"], cfg)
    events, on_thr = detect_events(feats["rms_db"], floor_db, cfg)
    table = describe_events(events, feats, x, fs)
    lags, ac, peaks = rhythm(feats["rms"], cfg.hop_s, cfg.max_lag_s)

    return TimeResult(signal=x, fs=fs, config=cfg, stats=stats, features=feats,
                      envelope=env, floor_db=floor_db, threshold_db=on_thr,
                      events=events, event_table=table,
                      rhythm_lags=lags, rhythm_ac=ac, rhythm_peaks=peaks)


def analyze_file(path, cfg: Optional[TimeConfig] = None) -> TimeResult:
    """Convenience: load a file and analyze it."""
    cfg = cfg or TimeConfig()
    x, fs = load_audio(path, cfg.target_sr)
    return analyze_signal(x, fs, cfg)


# ----------------------------------------------------------------------
# 8. OUTPUT HELPERS (text, figure, files)
# ----------------------------------------------------------------------
def format_summary(result: TimeResult) -> str:
    """Human-readable report (for the console or a GUI text box)."""
    lines = ["--- Global statistics ---"]
    lines += [f"{k:>14}: {v:.4f}" for k, v in result.stats.items()]

    lines.append(f"\n--- {len(result.event_table)} events detected ---")
    if result.event_table:
        header = list(result.event_table[0].keys())
        lines.append(" | ".join(f"{h:>12}" for h in header))
        for r in result.event_table:
            lines.append(" | ".join(f"{r[h]:>12}" for h in header))
    else:
        lines.append("None. Try lowering on_margin_db.")

    lines.append("\n--- Rhythm check ---")
    period = result.rhythm_period_s
    if period is None:
        lines.append("No clear repeating pattern.")
    else:
        strength = result.rhythm_ac[result.rhythm_peaks[0]]
        lines.append(f"Repeating pattern with period ~{period:.2f} s (strength {strength:.2f})")
    return "\n".join(lines)


def make_figure(result: TimeResult):
    """Build the 5-panel figure and return it. Does NOT call plt.show()."""
    import matplotlib.pyplot as plt

    x, fs, f = result.signal, result.fs, result.features
    t = np.arange(len(x)) / fs
    env = result.envelope[:len(x)]

    fig, ax = plt.subplots(5, 1, figsize=(12, 14))

    def shade(a):
        for s, e in result.events:
            a.axvspan(f["times"][s], f["times"][e - 1], color="orange", alpha=0.3)

    ax[0].plot(t, x, lw=0.4)
    ax[0].plot(t, env, color="red", lw=0.8, label="Hilbert envelope")
    shade(ax[0])
    ax[0].set_title("Waveform + envelope (orange = detected events)")
    ax[0].legend(loc="upper right")

    ax[1].plot(f["times"], f["rms_db"], label="RMS (dB)")
    ax[1].plot(f["times"], result.floor_db, "--", color="gray", label="noise floor")
    ax[1].plot(f["times"], result.threshold_db, ":", color="red", label="event threshold")
    shade(ax[1])
    ax[1].set_title("Short-time level")
    ax[1].set_ylabel("dB")
    ax[1].legend(loc="upper right")

    ax[2].plot(f["times"], f["zcr"], color="green")
    shade(ax[2])
    ax[2].set_title("Zero-crossing rate (high = noisy / high-frequency, low = tonal / low-frequency)")

    ax[3].plot(f["times"], f["kurt"], color="purple")
    shade(ax[3])
    ax[3].set_title("Per-frame kurtosis (spikes = impulsive sounds)")
    ax[3].set_xlabel("Time (s)")

    ax[4].plot(result.rhythm_lags, result.rhythm_ac)
    ax[4].plot(result.rhythm_lags[result.rhythm_peaks],
               result.rhythm_ac[result.rhythm_peaks], "rx")
    ax[4].set_title("Autocorrelation of level curve (peaks = repeating pattern)")
    ax[4].set_xlabel("Lag (s)")

    fig.tight_layout()
    return fig


def save_results(result: TimeResult, out_dir, stem: str, fig=None) -> List[Path]:
    """Write <stem>_time_events.csv and <stem>_time_plot.png into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    if result.event_table:
        csv_path = out_dir / f"{stem}_time_events.csv"
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=result.event_table[0].keys())
            w.writeheader()
            w.writerows(result.event_table)
        saved.append(csv_path)

    fig = fig or make_figure(result)
    png_path = out_dir / f"{stem}_time_plot.png"
    fig.savefig(png_path, dpi=130)
    saved.append(png_path)
    return saved