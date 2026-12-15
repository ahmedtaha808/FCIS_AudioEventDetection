import json
import os
import time

import numpy as np

import frequency_domain_analysis as fda
import preprocessing as pp
import temporal_pattern_analysis as tpa
import time_domain_analysis as tda

CLASSES = ["DoorKnocking", "DoorSlamming", "Footsteps", "GlassBreaking", "SmokeAlarm"]
PRETTY = {
    "DoorKnocking": "Door Knocking",
    "DoorSlamming": "Door Slamming",
    "Footsteps": "Footsteps",
    "GlassBreaking": "Glass Breaking",
    "SmokeAlarm": "Smoke Alarm",
}
GROUP_WEIGHTS = {"td": 0.30, "fd": 0.40, "tp": 0.30}
KERNEL_WIDTH = 1.5

FEATURE_INFO = {}
for _module in (tda, fda, tpa):
    FEATURE_INFO.update(_module.FEATURE_INFO)


def extract_features(signal, sample_rate, denoise=True):
    processed, snr_db = pp.preprocess(signal, sample_rate, denoise)
    ctx = pp.build_context(processed)
    features = {}
    features.update(tda.extract(ctx))
    features.update(fda.extract(ctx))
    features.update(tpa.extract(ctx))
    clean_features = {
        name: float(np.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6))
        for name, value in features.items()
    }
    return clean_features, ctx, snr_db


def list_wavs(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, filename)
        for filename in os.listdir(folder)
        if filename.lower().endswith(".wav")
    )


def find_class_dir(root, class_name):
    if not os.path.isdir(root):
        return None
    target = class_name.lower()
    for entry in os.listdir(root):
        if entry.lower().replace("_", "").replace(" ", "") == target:
            return os.path.join(root, entry)
    return None


class EventDetector:
    def __init__(self):
        self.names = []
        self.classes = list(CLASSES)
        self.median = None
        self.spread = None
        self.weights = None

    def fit_profiles(self, feats_by_class):
        self.classes = [cls for cls in CLASSES if feats_by_class.get(cls)]
        first_class_rows = next(iter(feats_by_class.values()))
        self.names = list(first_class_rows[0].keys())

        class_matrices = {
            cls: np.array([[row[name] for name in self.names] for row in feats_by_class[cls]])
            for cls in self.classes
        }
        medians = np.array([np.median(class_matrices[cls], axis=0) for cls in self.classes])
        mads = np.array([
            1.4826 * np.median(np.abs(class_matrices[cls] - np.median(class_matrices[cls], axis=0)), axis=0)
            for cls in self.classes
        ])

        pooled = np.vstack([class_matrices[cls] for cls in self.classes])
        global_spread = 1.4826 * np.median(np.abs(pooled - np.median(pooled, axis=0)), axis=0)
        global_spread = np.maximum(global_spread, 1e-6)

        self.median = medians
        self.spread = np.maximum(mads, 0.35 * global_spread[None, :])

        fisher = np.var(medians, axis=0) / (np.mean(self.spread ** 2, axis=0) + 1e-12)
        weights = np.clip(fisher, 0.0, 6.0) + 0.05
        for prefix, group_weight in GROUP_WEIGHTS.items():
            group_idx = [i for i, name in enumerate(self.names) if name.startswith(prefix + "_")]
            if group_idx:
                weights[group_idx] = weights[group_idx] / weights[group_idx].sum() * group_weight
        self.weights = weights / weights.sum()

    def calibrate(self, train_dir, noise_snrs=(), progress=None):
        feats_by_class = {}
        rng = np.random.default_rng(1)
        jobs = []
        for cls in CLASSES:
            class_dir = find_class_dir(train_dir, cls)
            if class_dir:
                jobs.extend((cls, path) for path in list_wavs(class_dir))

        for idx, (cls, path) in enumerate(jobs):
            signal, sample_rate = pp.read_wav(path)
            variants = [signal] + [
                pp.add_noise(pp.resample(signal, sample_rate), snr, "white", rng)
                for snr in noise_snrs
            ]
            for variant_idx, variant in enumerate(variants):
                sr = sample_rate if variant_idx == 0 else pp.TARGET_SR
                try:
                    features, _, _ = extract_features(variant, sr)
                except pp.SilentSignal:
                    continue
                feats_by_class.setdefault(cls, []).append(features)
            if progress:
                progress(idx + 1, len(jobs), path)

        if not feats_by_class:
            raise RuntimeError("No training recordings found in: %s" % train_dir)
        self.fit_profiles(feats_by_class)
        return feats_by_class

    def leave_one_out(self, feats_by_class):
        correct = 0
        total = 0
        for cls, rows in feats_by_class.items():
            if len(rows) < 3:
                continue
            for idx in range(len(rows)):
                subset = dict(feats_by_class)
                subset[cls] = rows[:idx] + rows[idx + 1:]
                temp_detector = EventDetector()
                temp_detector.fit_profiles(subset)
                predicted, _ = temp_detector.score(rows[idx])
                correct += int(predicted == cls)
                total += 1
        return correct / total if total else float("nan")

    def _membership(self, features):
        vector = np.array([features.get(name, 0.0) for name in self.names])
        distance = (vector[None, :] - self.median) / (KERNEL_WIDTH * self.spread)
        return np.exp(-0.5 * distance ** 2)

    def score(self, features):
        similarities = (self._membership(features) * self.weights[None, :]).sum(axis=1)
        scores = {cls: float(val) for cls, val in zip(self.classes, similarities)}
        return max(scores, key=scores.get), scores

    def explain(self, features, label, count=6):
        class_idx = self.classes.index(label)
        contributions = self._membership(features)[class_idx] * self.weights
        explanation = []
        for idx in np.argsort(contributions)[::-1][:count]:
            name = self.names[idx]
            explanation.append((
                name,
                features.get(name, 0.0),
                float(self.median[class_idx, idx]),
                FEATURE_INFO.get(name, ""),
            ))
        return explanation

    def recognize(self, path=None, signal=None, sr=None, denoise=True):
        start_time = time.perf_counter()
        if path is not None:
            signal, sr = pp.read_wav(path)
        try:
            features, ctx, snr_db = extract_features(signal, sr, denoise)
        except pp.SilentSignal:
            return {
                "label": None,
                "pretty": "No sound detected",
                "similarity": 0.0,
                "margin": 0.0,
                "scores": {},
                "features": {},
                "ctx": None,
                "snr": None,
                "seconds": time.perf_counter() - start_time,
            }
        label, scores = self.score(features)
        ranked = sorted(scores.values(), reverse=True)
        margin = ranked[0] - ranked[1] if len(ranked) > 1 else ranked[0]
        return {
            "label": label,
            "pretty": PRETTY[label],
            "similarity": scores[label],
            "margin": margin,
            "scores": scores,
            "features": features,
            "ctx": ctx,
            "snr": snr_db,
            "seconds": time.perf_counter() - start_time,
        }

    def save(self, path):
        payload = {
            "names": self.names,
            "classes": self.classes,
            "median": self.median.tolist(),
            "spread": self.spread.tolist(),
            "weights": self.weights.tolist(),
        }
        with open(path, "w") as file_handle:
            json.dump(payload, file_handle)

    @classmethod
    def load(cls, path):
        with open(path) as file_handle:
            data = json.load(file_handle)
        detector = cls()
        detector.names = data["names"]
        detector.classes = data["classes"]
        detector.median = np.array(data["median"])
        detector.spread = np.array(data["spread"])
        detector.weights = np.array(data["weights"])
        return detector


def evaluate_folder(detector, test_dir, denoise=True, snr_db=None, noise_kind="white", progress=None):
    rng = np.random.default_rng(7)
    rows = []
    jobs = []
    for cls in CLASSES:
        class_dir = find_class_dir(test_dir, cls)
        if class_dir:
            jobs.extend((cls, path) for path in list_wavs(class_dir))

    for idx, (cls, path) in enumerate(jobs):
        signal, sample_rate = pp.read_wav(path)
        if snr_db is not None:
            signal = pp.add_noise(pp.resample(signal, sample_rate), snr_db, noise_kind, rng)
            sample_rate = pp.TARGET_SR
        result = detector.recognize(signal=signal, sr=sample_rate, denoise=denoise)
        row = {
            "file": path,
            "true": cls,
            "pred": result["label"],
            "similarity": result["similarity"],
            "seconds": result["seconds"],
        }
        rows.append(row)
        if progress:
            progress(idx + 1, len(jobs), row)
    return rows


def accuracy(rows):
    if not rows:
        return float("nan")
    return float(np.mean([row["true"] == row["pred"] for row in rows]))
