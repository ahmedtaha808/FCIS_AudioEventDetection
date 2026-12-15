import argparse
import sys
from pathlib import Path

import time_analysis as tda
import frequency_domain_analysis as fda

# ----------------------------------------------------------------------
# >>> PUT YOUR AUDIO FILE PATH HERE <<<
# Keep the r before the quotes so Windows backslashes are read correctly.
# ----------------------------------------------------------------------
AUDIO_PATH = r"D:\university\coding\dsp project\FCIS_AudioEventDetection\Dataset\test.mp3"

ROOT = Path(__file__).resolve().parent.parent   # main.py is in Src/, project root is one level up
OUTPUT_DIR = ROOT / "Output"


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def get_audio_path() -> Path:
    """Return AUDIO_PATH as a Path, or exit with a clear message if it is wrong."""
    path = Path(AUDIO_PATH)
    if not path.is_file():
        sys.exit(f"Audio file not found:\n  {path}\n"
                 f"Edit AUDIO_PATH at the top of main.py so it points to your file.")
    return path


def parse_args():
    ap = argparse.ArgumentParser(description="Smart-room audio analysis")
    ap.add_argument("--out", default=str(OUTPUT_DIR), help="output folder (default: Output/)")
    ap.add_argument("--no-show", action="store_true", help="do not open plot windows")
    return ap.parse_args()


# ----------------------------------------------------------------------
# pipeline stages
# ----------------------------------------------------------------------
def run_time_analysis(x, fs, cfg, out_dir, stem, show):
    print("\n=== TIME-DOMAIN ANALYSIS ===")
    result = tda.analyze_signal(x, fs, cfg)
    print(tda.format_summary(result))

    fig = tda.make_figure(result)
    for path in tda.save_results(result, out_dir, stem, fig=fig):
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
    audio_path = get_audio_path()
    out_dir = Path(args.out)
    stem = audio_path.stem
    show = not args.no_show

    cfg = tda.TimeConfig()          # edit settings here, e.g. tda.TimeConfig(on_margin_db=8)

    print(f"Audio file : {audio_path}")
    x, fs = tda.load_audio(audio_path, cfg.target_sr)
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