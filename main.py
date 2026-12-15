import argparse
import os
import sys

FROZEN = getattr(sys, "frozen", False)
HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = getattr(sys, "_MEIPASS", HERE)
sys.path.insert(0, os.path.join(HERE, "Src"))

import EventDetection as ed

PROFILE_FILE = "profiles.json"
DATA_ROOT = os.path.dirname(sys.executable) if FROZEN else HERE
TRAIN_DIR = os.path.join(DATA_ROOT, "Dataset", "Train")
TEST_DIR = os.path.join(DATA_ROOT, "Dataset", "Test")


def load_detector(force_calibrate=False):
    bundled = os.path.join(BUNDLE, PROFILE_FILE)
    if not force_calibrate and os.path.isfile(bundled):
        return ed.EventDetector.load(bundled)

    detector = ed.EventDetector()
    print("Calibrating reference profiles from %s ..." % TRAIN_DIR)
    feats = detector.calibrate(
        TRAIN_DIR,
        progress=lambda idx, total, _path: print("\r  %d/%d" % (idx, total), end=""),
    )
    print("\nLeave-one-out accuracy on the design set: %.1f%%" % (100.0 * detector.leave_one_out(feats)))
    output_path = os.path.join(HERE, PROFILE_FILE)
    detector.save(output_path)
    print("Saved", output_path)
    return detector


def print_result(path, result):
    print("Input: %s" % path)
    print("  Detected event  : %s" % result["pretty"])
    print("  Similarity score: %.0f%%" % (100.0 * result["similarity"]))
    print("  Processing time : %.2f seconds" % result["seconds"])


def main():
    parser = argparse.ArgumentParser(description="Smart Room Sound Monitor - DSP Audio Event Detection")
    parser.add_argument("files", nargs="*", help="WAV files to classify (omit to open the GUI)")
    parser.add_argument("--calibrate", action="store_true", help="rebuild the reference profiles")
    parser.add_argument("--eval", action="store_true", help="evaluate Dataset/Test")
    args = parser.parse_args()

    if args.calibrate:
        load_detector(force_calibrate=True)
        return

    try:
        detector = load_detector()
    except Exception as exc:
        message = "Could not load or build the reference profiles:\n%s" % exc
        if FROZEN or not (args.files or args.eval):
            import tkinter as tk
            from tkinter import messagebox

            tk.Tk().withdraw()
            messagebox.showerror("Smart Room Sound Monitor", message)
        else:
            print(message)
        sys.exit(1)

    if args.eval:
        rows = ed.evaluate_folder(detector, TEST_DIR)
        for row in rows:
            print(
                "%-14s -> %-14s %4.0f%%  %.2fs  %s"
                % (
                    row["true"],
                    row["pred"],
                    100.0 * row["similarity"],
                    row["seconds"],
                    os.path.basename(row["file"]),
                )
            )
        print("Accuracy: %.1f%% (%d files)" % (100.0 * ed.accuracy(rows), len(rows)))
    elif args.files:
        for file_path in args.files:
            print_result(file_path, detector.recognize(path=file_path))
    else:
        import gui

        gui.run(detector, TEST_DIR if os.path.isdir(TEST_DIR) else None)


if __name__ == "__main__":
    main()
