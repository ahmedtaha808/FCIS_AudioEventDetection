"""
time_analysis.py  --  Time-domain analysis for the Smart Room Sound Monitor
===========================================================================
Everything here is implemented from scratch with NumPy (no librosa, no ML).
Only file loading uses scipy.io.wavfile (allowed: "basic audio loading").

What it extracts (and WHY it helps tell the five sounds apart)
--------------------------------------------------------------
 feature            meaning                                  separates
 -----------------  ---------------------------------------  -------------------------------
 attack_ms          time for envelope to rise 10% -> 90%     slam/glass (very fast) vs
                    of its peak                              footstep/knock (slower, softer)
 decay_ms           time from peak to -20 dB                 glass (long ringing tail) vs
                                                             knock (short, dry thump)
 duration_ms        mean length of an active event           alarm (long beeps) vs knock/step
 crest_factor       peak / RMS                               impulsive (knock, slam, glass)
                                                             vs steady tone (alarm ~ 1.41)
 dynamic_range_db   loud-part vs. background level           bursty sounds vs. continuous
 zcr_mean / std     zero-crossing rate (a cheap pitch /      slam, footstep = LOW zcr (low-freq
                    noisiness proxy)                         thump); glass = HIGH zcr;
                                                             alarm = stable zcr (std ~ 0)
 active_ratio       fraction of time the sound is "on"       alarm high, knock/step low
 n_events, ioi_*    number of segments, gaps between them    bridge to the temporal-pattern
                    (used by the temporal-analysis part)     stage: knock/step repeat, slam
                                                             and glass usually single

Noise robustness
----------------
 * Signal is peak-normalised so absolute volume doesn't matter.
 * The background level is estimated from the quietest frames (percentile)
   and subtracted from the energy ("energy-floor subtraction").
 * The event threshold is ADAPTIVE (relative to floor and peak), not fixed.
"""
import numpy as np
from scipy.io import wavfile  # loading only

EPS = 1e-12


# --------------------------------------------------------------------------
# 0. Loading / preprocessing
# --------------------------------------------------------------------------
def load_audio(path):
    """Load WAV -> mono float64 in [-1, 1]. Returns (signal, sample_rate)."""
    sr, x = wavfile.read(path)
    if x.dtype.kind == "i":
        x = x / float(np.iinfo(x.dtype).max)
    elif x.dtype.kind == "u":
        x = (x - 128.0) / 128.0
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def preprocess(x):
    """Remove DC offset and normalise peak to 1 (volume independence)."""
    x = x - np.mean(x)
    peak = np.max(np.abs(x))
    return x / (peak + EPS)


# --------------------------------------------------------------------------
# 1. Framing and short-time measures
# --------------------------------------------------------------------------
def frame_signal(x, frame_len, hop):
    """Split x into overlapping frames (rows). Zero-pads the tail."""
    n = 1 + max(0, int(np.ceil((len(x) - frame_len) / hop)))
    pad = (n - 1) * hop + frame_len - len(x)
    x = np.pad(x, (0, max(pad, 0)))
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def short_time_energy(frames):
    """Mean squared amplitude of each frame."""
    return np.mean(frames ** 2, axis=1)


def rms_db(frames):
    """Frame RMS level in dB (relative to full scale)."""
    return 10.0 * np.log10(short_time_energy(frames) + EPS)


def zero_crossing_rate(frames):
    """Fraction of adjacent sample pairs whose sign changes, per frame."""
    s = np.sign(frames)
    s[s == 0] = 1
    return np.mean(s[:, 1:] != s[:, :-1], axis=1)


def amplitude_envelope(x, sr, smooth_ms=2.0):
    """Fine envelope: |x| smoothed with a moving average (cumsum trick, O(N))."""
    w = max(1, int(sr * smooth_ms / 1000))
    a = np.abs(x)
    c = np.cumsum(np.insert(a, 0, 0.0))
    env = np.empty_like(a)
    half = w // 2
    lo = np.clip(np.arange(len(a)) - half, 0, len(a))
    hi = np.clip(np.arange(len(a)) + w - half, 0, len(a))
    env = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    return env


# --------------------------------------------------------------------------
# 2. Noise-robust event segmentation
# --------------------------------------------------------------------------
def estimate_noise_floor_db(level_db, pct=10):
    """Background level = low percentile of frame levels."""
    return np.percentile(level_db, pct)


def segment_events(level_db, hop_s, min_event_ms=20, merge_gap_ms=60):
    """
    Adaptive thresholding of the frame level curve.
    threshold = floor + max(6 dB, 30% of (peak - floor))
    Returns list of (start_frame, end_frame) (end exclusive).
    """
    floor = estimate_noise_floor_db(level_db)
    peak = np.max(level_db)
    thr = floor + max(6.0, 0.30 * (peak - floor))
    active = level_db > thr

    # find runs of True
    d = np.diff(np.concatenate(([0], active.astype(int), [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    runs = list(zip(starts, ends))

    # merge runs separated by short gaps (e.g. ringing dips inside one event)
    merge_gap = int(round(merge_gap_ms / 1000 / hop_s))
    merged = []
    for s, e in runs:
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # drop very short blips
    min_len = max(1, int(round(min_event_ms / 1000 / hop_s)))
    return [(s, e) for s, e in merged if e - s >= min_len], floor, thr


# --------------------------------------------------------------------------
# 3. Per-event envelope shape: attack and decay
# --------------------------------------------------------------------------
def attack_time_ms(env, sr):
    """Time for the envelope to go from 10% to 90% of its peak (before peak)."""
    p = int(np.argmax(env))
    peak = env[p]
    if peak < EPS or p == 0:
        return 0.0
    seg = env[: p + 1]
    t10 = np.argmax(seg >= 0.1 * peak)
    t90 = np.argmax(seg >= 0.9 * peak)
    return max(t90 - t10, 0) * 1000.0 / sr


def decay_time_ms(env, sr, drop_db=20.0):
    """Time from the peak until the envelope has fallen by drop_db."""
    p = int(np.argmax(env))
    peak = env[p]
    after = env[p:]
    below = np.where(after <= peak * 10 ** (-drop_db / 20.0))[0]
    n = below[0] if len(below) else len(after)  # capped at segment end
    return n * 1000.0 / sr


# --------------------------------------------------------------------------
# 4. Main entry point
# --------------------------------------------------------------------------
def extract_time_features(x, sr, frame_ms=25, hop_ms=10):
    """Return dict of time-domain features for one recording."""
    x = preprocess(x)
    frame_len = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    hop_s = hop / sr

    frames = frame_signal(x, frame_len, hop)
    level = rms_db(frames)
    zcr = zero_crossing_rate(frames)
    env = amplitude_envelope(x, sr)

    events, floor, thr = segment_events(level, hop_s)

    # ---- global features ----
    rms_all = np.sqrt(np.mean(x ** 2))
    f = {
        "crest_factor": float(np.max(np.abs(x)) / (rms_all + EPS)),
        "dynamic_range_db": float(np.max(level) - floor),
        "noise_floor_db": float(floor),
        "n_events": len(events),
    }

    # ---- features over the ACTIVE frames only (so silence/noise is ignored) ----
    act = np.zeros(len(level), bool)
    for s, e in events:
        act[s:e] = True
    f["active_ratio"] = float(act.mean())
    z = zcr[act] if act.any() else zcr
    f["zcr_mean"] = float(z.mean())
    f["zcr_std"] = float(z.std())
    f["level_std_db"] = float(level[act].std()) if act.any() else 0.0

    # ---- per-event envelope shape, averaged ----
    att, dec, dur, onsets = [], [], [], []
    for s, e in events:
        a, b = s * hop, min(e * hop + frame_len, len(x))
        seg = env[a:b]
        if len(seg) < 4:
            continue
        att.append(attack_time_ms(seg, sr))
        dec.append(decay_time_ms(seg, sr))
        dur.append((e - s) * hop_s * 1000.0)
        onsets.append(a / sr)

    f["attack_ms"] = float(np.mean(att)) if att else 0.0
    f["decay_ms"] = float(np.mean(dec)) if dec else 0.0
    f["duration_ms"] = float(np.mean(dur)) if dur else 0.0

    # inter-onset intervals (handed to the temporal-pattern stage)
    if len(onsets) >= 2:
        ioi = np.diff(onsets)
        f["ioi_mean_s"] = float(ioi.mean())
        f["ioi_cv"] = float(ioi.std() / (ioi.mean() + EPS))  # 0 = perfectly regular
    else:
        f["ioi_mean_s"], f["ioi_cv"] = 0.0, 0.0

    # raw curves, handy for plotting in the report
    f["_curves"] = {"level_db": level, "zcr": zcr, "env": env,
                    "events": events, "hop_s": hop_s, "threshold_db": thr}
    return f


def add_noise(x, snr_db, rng=None):
    """Mix white noise at a given SNR (for robustness tests)."""
    rng = rng or np.random.default_rng(0)
    p = np.mean(x ** 2)
    n = rng.standard_normal(len(x)) * np.sqrt(p / 10 ** (snr_db / 10))
    return x + n


# --------------------------------------------------------------------------
# Demo: python time_analysis.py [file1.wav file2.wav ...]
# Without arguments it runs on synthetic stand-ins for the five sounds.
# --------------------------------------------------------------------------
def _synthetic(sr=16000, seed=1):
    rng = np.random.default_rng(seed)
    t = lambda d: np.arange(int(sr * d)) / sr
    out = {}

    def place(sig_len, items):
        y = np.zeros(int(sr * sig_len))
        for t0, s in items:
            i = int(t0 * sr); y[i:i + len(s)] += s[: len(y) - i]
        return y

    knock = lambda: np.sin(2*np.pi*180*t(.12)) * np.exp(-t(.12)*45) * (1 - np.exp(-t(.12)*900))
    out["knocking"] = place(3, [(.4 + .45*k, knock()) for k in range(4)])
    out["slam"] = place(3, [(.8, rng.standard_normal(int(sr*.6)) * 0 +
                             (np.sin(2*np.pi*70*t(.6)) + .4*np.sin(2*np.pi*130*t(.6)))
                             * np.exp(-t(.6)*9))])
    g = (rng.standard_normal(int(sr*1.2)) * np.exp(-t(1.2)*6)
         + .6*np.sin(2*np.pi*4200*t(1.2)) * np.exp(-t(1.2)*4))
    out["glass"] = place(3, [(.8, g)])
    step = lambda: np.convolve(rng.standard_normal(int(sr*.18)), np.ones(40)/40, "same") \
        * np.exp(-t(.18)*22) * (1 - np.exp(-t(.18)*250))
    out["footsteps"] = place(4, [(.3 + .55*k + .02*rng.standard_normal(), .4*step()) for k in range(6)])
    beep = np.sin(2*np.pi*3100*t(.4)) * (1 - np.exp(-t(.4)*600))
    out["alarm"] = place(4, [(.2 + .6*k, beep) for k in range(6)])
    return out, sr


if __name__ == "__main__":
    import sys
    show = ["attack_ms", "decay_ms", "duration_ms", "crest_factor", "dynamic_range_db",
            "zcr_mean", "zcr_std", "active_ratio", "n_events", "ioi_cv"]
    if len(sys.argv) > 1:
        sigs = {p: load_audio(p) for p in sys.argv[1:]}
    else:
        syn, sr = _synthetic()
        sigs = {k: (v, sr) for k, v in syn.items()}
        sigs.update({k + " @10dB SNR": (add_noise(v, 10), sr) for k, v in syn.items()})

    print(f"{'recording':<22}" + "".join(f"{s[:11]:>12}" for s in show))
    for name, (x, sr) in sigs.items():
        f = extract_time_features(x, sr)
        print(f"{name:<22}" + "".join(f"{f[s]:>12.3f}" for s in show))