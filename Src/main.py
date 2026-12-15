import argparse
import csv
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

import time_analysis as tda
import frequency_domain_analysis as fda

# ----------------------------------------------------------------------
# >>> PUT YOUR AUDIO FILE PATH HERE <<<
# Keep the r before the quotes so Windows backslashes are read correctly.
# (You can also pass a file on the command line:  python main.py clip.wav)
# ----------------------------------------------------------------------
AUDIO_PATH = r"D:\university\coding\dsp project\FCIS_AudioEventDetection\Dataset\test2.mp3"

ROOT = Path(__file__).resolve().parent.parent   # main.py is in Src/, project root is one level up
OUTPUT_DIR = ROOT / "Output"


# ----------------------------------------------------------------------
# configuration / result containers
# (the new time_analysis.py works with plain numbers, so main.py keeps
#  the settings and wraps its output here)
# ----------------------------------------------------------------------
@dataclass
class TimeConfig:
    target_sr: int = 16000     # all audio is resampled to this rate
    frame_s: float = 0.025     # 25 ms frames
    hop_s: float = 0.010       # 10 ms hop


@dataclass
class TimeResult:
    signal: np.ndarray                 # preprocessed (DC-free, peak-normalised) signal
    fs: int
    features: dict                     # scalar features from tda.extract_time_features
    curves: dict                       # level_db, zcr, env, events, hop_s, threshold_db
    events: list                       # [(start_frame, end_frame), ...]  (end exclusive)
    event_table: list = field(default_factory=list)   # one dict per event


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def get_audio_path(cli_path=None) -> Path:
    """Return the audio path (CLI argument wins over AUDIO_PATH), or exit with a clear message."""
    path = Path(cli_path) if cli_path else Path(AUDIO_PATH)
    if not path.is_file():
        sys.exit(f"Audio file not found:\n  {path}\n"
                 f"Edit AUDIO_PATH at the top of main.py or pass a file path as an argument.")
    return path


def parse_args():
    ap = argparse.ArgumentParser(description="Smart-room audio analysis")
    ap.add_argument("audio", nargs="?", default=None, help="audio file (default: AUDIO_PATH)")
    ap.add_argument("--out", default=str(OUTPUT_DIR), help="output folder (default: Output/)")
    ap.add_argument("--no-show", action="store_true", help="do not open plot windows")
    return ap.parse_args()


def load_audio(path: Path, target_sr: int):
    """
    Load WAV/MP3/FLAC/OGG -> mono float64 at target_sr.
    WAV uses the loader in time_analysis; other formats need `pip install soundfile`
    (libsndfile >= 1.1 reads MP3). Resampling uses scipy's basic polyphase resampler.
    """
    if path.suffix.lower() == ".wav":
        x, sr = tda.load_audio(str(path))
    else:
        try:
            import soundfile as sf
        except ImportError:
            sys.exit("Reading non-WAV files needs soundfile:  pip install soundfile\n"
                     "(or convert the file to .wav)")
        x, sr = sf.read(str(path), always_2d=True)
        x = x.mean(axis=1).astype(np.float64)

    if sr != target_sr:
        from scipy.signal import resample_poly
        r = Fraction(target_sr, sr).limit_denominator(1000)
        x = resample_poly(x, r.numerator, r.denominator)
    return x, target_sr


# ----------------------------------------------------------------------
# time-domain wrappers (build the result object, summary, figure, files)
# ----------------------------------------------------------------------
def analyze_time(x, fs, cfg) -> TimeResult:
    feats = tda.extract_time_features(x, fs,
                                      frame_ms=cfg.frame_s * 1000,
                                      hop_ms=cfg.hop_s * 1000)
    curves = feats.pop("_curves")
    sig = tda.preprocess(x)            # same signal the features were computed on
    env = curves["env"]
    frame_len = int(fs * cfg.frame_s)
    hop = int(fs * cfg.hop_s)

    table = []
    for i, (s, e) in enumerate(curves["events"], 1):
        a, b = s * hop, min(e * hop + frame_len, len(sig))
        seg = env[a:b]
        if len(seg) < 4:
            continue
        table.append({
            "event": i,
            "start_s": a / fs,
            "end_s": b / fs,
            "duration_ms": (e - s) * hop / fs * 1000,
            "attack_ms": tda.attack_time_ms(seg, fs),
            "decay_ms": tda.decay_time_ms(seg, fs),
            "zcr_mean": float(np.mean(curves["zcr"][s:e])),
            "peak_db": float(np.max(curves["level_db"][s:e])),
        })
    return TimeResult(sig, fs, feats, curves, curves["events"], table)


def format_time_summary(r: TimeResult) -> str:
    f = r.features
    lines = [
        f"Events found      : {f['n_events']}",
        f"Noise floor       : {f['noise_floor_db']:.1f} dB   (threshold {r.curves['threshold_db']:.1f} dB)",
        f"Dynamic range     : {f['dynamic_range_db']:.1f} dB",
        f"Crest factor      : {f['crest_factor']:.2f}",
        f"Active ratio      : {f['active_ratio']:.2f}",
        f"ZCR mean / std    : {f['zcr_mean']:.3f} / {f['zcr_std']:.3f}",
        f"Attack / decay    : {f['attack_ms']:.1f} ms / {f['decay_ms']:.1f} ms",
        f"Mean duration     : {f['duration_ms']:.0f} ms",
        f"Gap mean / CV     : {f['ioi_mean_s']:.2f} s / {f['ioi_cv']:.2f}",
    ]
    if r.event_table:
        lines.append("\n  #   start(s)  end(s)  dur(ms)  attack(ms)  decay(ms)   zcr   peak(dB)")
        for t in r.event_table[:20]:
            lines.append(f"{t['event']:>3}  {t['start_s']:>8.2f} {t['end_s']:>7.2f} {t['duration_ms']:>8.0f} "
                         f"{t['attack_ms']:>10.1f} {t['decay_ms']:>10.1f} {t['zcr_mean']:>6.3f} {t['peak_db']:>9.1f}")
        if len(r.event_table) > 20:
            lines.append(f"  ... {len(r.event_table) - 20} more events")
    return "\n".join(lines)


def make_time_figure(r: TimeResult):
    import matplotlib.pyplot as plt
    c, fs = r.curves, r.fs
    t_sig = np.arange(len(r.signal)) / fs
    t_fr = np.arange(len(c["level_db"])) * c["hop_s"]

    fig, ax = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(t_sig, r.signal, lw=0.5)
    ax[0].plot(t_sig[:len(c["env"])], c["env"][:len(t_sig)], "r", lw=0.8, label="envelope")
    ax[0].set_ylabel("amplitude"); ax[0].legend(loc="upper right")
    ax[1].plot(t_fr, c["level_db"])
    ax[1].axhline(c["threshold_db"], color="r", ls="--", label="threshold")
    ax[1].axhline(r.features["noise_floor_db"], color="g", ls=":", label="noise floor")
    ax[1].set_ylabel("level (dB)"); ax[1].legend(loc="upper right")
    ax[2].plot(t_fr, c["zcr"]); ax[2].set_ylabel("ZCR")
    ax[3].plot(t_fr, c["level_db"], color="gray", lw=0.6)
    ax[3].set_ylabel("detected events"); ax[3].set_xlabel("time (s)")
    for s, e in r.events:
        for a in ax:
            a.axvspan(s * c["hop_s"], e * c["hop_s"], color="orange", alpha=0.25)
    ax[0].set_title("Time-domain analysis")
    fig.tight_layout()
    return fig


def save_time_results(r: TimeResult, out_dir, stem, fig=None):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    if r.event_table:
        p = out_dir / f"{stem}_time_events.csv"
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r.event_table[0].keys()))
            w.writeheader(); w.writerows(r.event_table)
        paths.append(p)
    if fig is not None:
        p = out_dir / f"{stem}_time_analysis.png"
        fig.savefig(p, dpi=130)
        paths.append(p)
    return paths


# ----------------------------------------------------------------------
# pipeline stages
# ----------------------------------------------------------------------
def run_time_analysis(x, fs, cfg, out_dir, stem, show):
    print("\n=== TIME-DOMAIN ANALYSIS ===")
    result = analyze_time(x, fs, cfg)
    print(format_time_summary(result))

    fig = make_time_figure(result)
    for path in save_time_results(result, out_dir, stem, fig=fig):
        print(f"Saved {path}")

    # Plot display is deferred until all pipeline stages have created their figures.
    return result


def run_frequency_analysis(time_result, cfg, out_dir, stem):
    """Run spectral analysis on the preprocessed signal from time analysis."""
    print("\n=== FREQUENCY-DOMAIN ANALYSIS ===")
    result = fda.analyze_signal(
        time_result.signal,
        time_result.fs,
        frame_s=cfg.frame_s,
        hop_s=cfg.hop_s,
        events=time_result.events,
    )
    print(fda.format_summary(result))

    fig = fda.make_figure(result)
    for path in fda.save_results(result, out_dir, stem, fig=fig):
        print(f"Saved {path}")
    return result


# def run_pattern_analysis(time_result, freq_result, out_dir, stem, show):
#     import temporal_pattern_analysis as tpa
#     ...  # time_result.event_table and time_result.features are ready to use


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main():
    args = parse_args()
    audio_path = get_audio_path(args.audio)
    out_dir = Path(args.out)
    stem = audio_path.stem
    show = not args.no_show

    cfg = TimeConfig()          # edit settings here, e.g. TimeConfig(target_sr=22050)

    print(f"Audio file : {audio_path}")
    x, fs = load_audio(audio_path, cfg.target_sr)
    print(f"Loaded     : {len(x) / fs:.1f} s at {fs} Hz")

    # Both analyses use the same frame and hop lengths so event frame indices
    # from the time-domain detector align with the spectral feature frames.
    time_result = run_time_analysis(x, fs, cfg, out_dir, stem, show=False)
    freq_result = run_frequency_analysis(time_result, cfg, out_dir, stem)

    if show:
        import matplotlib.pyplot as plt
        plt.show()

    # Keep the original return value for compatibility with existing callers.
    return time_result


if __name__ == "__main__":
    main()