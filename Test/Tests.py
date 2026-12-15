import os
import sys
import tempfile
import unittest
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Src"))

import EventDetection as ed
import preprocessing as pp


def make_beeps(sr=16000, freq=3000.0, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros(int(3.5 * sr))
    t = np.arange(int(0.4 * sr)) / sr
    for idx in range(3):
        start = int((0.3 + idx * 1.0) * sr)
        out[start:start + len(t)] += np.sin(2.0 * np.pi * freq * t)
    return out + 0.001 * rng.standard_normal(len(out))


class TestDSP(unittest.TestCase):
    def test_fft_matches_numpy(self):
        x = (
            np.random.default_rng(1).standard_normal((5, 256))
            + 1j * np.random.default_rng(2).standard_normal((5, 256))
        )
        self.assertLess(np.abs(pp.fft(x) - np.fft.fft(x)).max(), 1e-9)

    def test_ifft_roundtrip(self):
        x = np.random.default_rng(3).standard_normal(1024)
        self.assertLess(np.abs(pp.ifft(pp.fft(x)).real - x).max(), 1e-10)

    def test_stft_istft_reconstruction(self):
        x = np.random.default_rng(4).standard_normal(9000)
        y = pp.istft(pp.stft(x), len(x))
        self.assertLess(np.abs(y[600:-600] - x[600:-600]).max(), 1e-9)

    def test_wav_reader_16bit(self):
        x = 0.5 * np.sin(2.0 * np.pi * 440.0 * np.arange(8000) / 8000.0)
        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = os.path.join(tmp_dir, "t.wav")
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(8000)
                wf.writeframes((x * 32767).astype("<i2").tobytes())
            y, sr = pp.read_wav(wav_path)
        self.assertEqual(sr, 8000)
        self.assertLess(np.abs(x - y).max(), 1e-4)

    def test_resample_length_and_tone(self):
        sr = 44100
        x = np.sin(2.0 * np.pi * 1000.0 * np.arange(sr) / sr)
        y = pp.resample(x, sr)
        self.assertEqual(len(y), 16000)
        spec = np.abs(pp.fft(np.pad(y, (0, 16384 - 16000))))[:8192]
        self.assertAlmostEqual(np.argmax(spec) * 16000.0 / 16384.0, 1000.0, delta=20.0)


class TestFeatures(unittest.TestCase):
    def test_feature_counts(self):
        features, _, _ = ed.extract_features(make_beeps(), 16000)
        td_count = sum(1 for k in features if k.startswith("td_"))
        fd_count = sum(1 for k in features if k.startswith("fd_"))
        tp_count = sum(1 for k in features if k.startswith("tp_"))
        self.assertEqual(len(features), 15)
        self.assertEqual(td_count, 5)
        self.assertEqual(fd_count, 5)
        self.assertEqual(tp_count, 5)

    def test_volume_invariance(self):
        x = make_beeps()
        a, _, _ = ed.extract_features(x, 16000)
        b, _, _ = ed.extract_features(0.03 * x, 16000)
        for key in a:
            self.assertAlmostEqual(a[key], b[key], places=5, msg=key)

    def test_all_features_finite(self):
        features, _, _ = ed.extract_features(make_beeps(), 16000)
        self.assertTrue(all(np.isfinite(val) for val in features.values()))

    def test_alarm_is_tonal_and_periodic(self):
        features, _, _ = ed.extract_features(make_beeps(), 16000)
        self.assertGreater(features["fd_tonal_ratio"], 0.6)
        self.assertAlmostEqual(features["fd_rolloff85"], 3000.0, delta=150.0)
        self.assertGreaterEqual(features["tp_onset_count"], 3)
        self.assertLess(features["tp_duty_cycle"], 0.7)
        self.assertAlmostEqual(features["tp_env_period"], 1.0, delta=0.1)

    def test_denoise_reduces_noise_in_gaps(self):
        sr = 16000
        x = make_beeps()
        noisy = pp.add_noise(x, 5, "white")
        normalized = noisy / np.abs(noisy).max()
        cleaned, _ = pp.spectral_denoise(normalized)
        gap = slice(int(0.8 * sr), int(1.2 * sr))
        before = np.mean(normalized[gap] ** 2)
        self.assertLess(np.mean(cleaned[gap] ** 2), 0.5 * before)

    def test_silent_input_rejected(self):
        with self.assertRaises(pp.SilentSignal):
            ed.extract_features(np.zeros(16000), 16000)


def report():
    train_dir = os.path.join(ROOT, "Dataset", "Train")
    test_dir = os.path.join(ROOT, "Dataset", "Test")
    if not (os.path.isdir(train_dir) and os.path.isdir(test_dir)):
        print("\nDataset/Train or Dataset/Test not found - skipping evaluation.")
        return

    detector = ed.EventDetector()
    print("\n=== Calibrating on Dataset/Train ===")
    feats = detector.calibrate(train_dir)
    print("design recordings per class:", {cls: len(rows) for cls, rows in feats.items()})
    print("leave-one-out accuracy on the design set: %.1f%%" % (100.0 * detector.leave_one_out(feats)))

    print("\n=== Unseen recordings (Dataset/Test) ===")
    rows = ed.evaluate_folder(detector, test_dir)
    print("overall accuracy: %.1f%%  (%d files)" % (100.0 * ed.accuracy(rows), len(rows)))
    print(
        "processing time: mean %.2fs, max %.2fs"
        % (np.mean([r["seconds"] for r in rows]), np.max([r["seconds"] for r in rows]))
    )

    classes = ed.CLASSES
    cm = np.zeros((len(classes), len(classes)), int)
    for row in rows:
        if row["pred"] in classes:
            cm[classes.index(row["true"]), classes.index(row["pred"])] += 1

    print("\nconfusion matrix (rows = true, cols = detected)")
    print(" " * 15 + "".join("%-9s" % cls[:8] for cls in classes) + "  recall")
    for idx, cls in enumerate(classes):
        recall = 100.0 * cm[idx, idx] / max(cm[idx].sum(), 1)
        print("%-15s" % cls + "".join("%-9d" % val for val in cm[idx]) + "  %.0f%%" % recall)

    for row in rows:
        if row["true"] != row["pred"]:
            print("  MISS: %-14s -> %-14s %s" % (row["true"], row["pred"], os.path.relpath(row["file"], ROOT)))

    print("\n=== Noise robustness (accuracy on Dataset/Test + added noise) ===")
    print("SNR      white+NR  white raw   pink+NR  pink raw      (NR = noise reduction)")
    for snr in (30, 20, 10, 5, 0):
        accs = [
            ed.accuracy(ed.evaluate_folder(detector, test_dir, denoise=dn, snr_db=snr, noise_kind=kind))
            for kind in ("white", "pink")
            for dn in (True, False)
        ]
        print("%2d dB     %5.1f%%    %5.1f%%     %5.1f%%   %5.1f%%" % ((snr,) + tuple(100.0 * a for a in accs)))


if __name__ == "__main__":
    skip_eval = "--no-eval" in sys.argv
    if skip_eval:
        sys.argv.remove("--no-eval")
    result = unittest.main(exit=False, verbosity=2)
    if not skip_eval:
        report()
    sys.exit(0 if result.result.wasSuccessful() else 1)
