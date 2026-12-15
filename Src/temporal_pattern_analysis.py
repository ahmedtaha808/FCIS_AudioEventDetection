import numpy as np

import preprocessing as pp
from preprocessing import EPS

FEATURE_INFO = {
    "tp_onset_count": "Number of detected onsets: few for knocks/slams/glass, many for footsteps and alarms.",
    "tp_ioi_cv": "Inter-onset interval regularity (CV): low for regular knocks, higher for random glass.",
    "tp_burst_dur_cv": "Burst duration regularity (CV): measures consistency of active sound bursts.",
    "tp_duty_cycle": "Active duration / total span: near 1.0 for continuous shatter, lower for sparse hits.",
    "tp_env_period": "Envelope repetition period (s): captures periodic tempo of alarms, footsteps, and knocks.",
}


def onset_strength(ctx):
    log_mag = np.log1p(1000.0 * ctx.mag / (ctx.mag.max() + EPS))
    pos_diff = np.maximum(log_mag[1:] - log_mag[:-1], 0.0).mean(axis=1)
    flux_curve = np.concatenate([[0.0], pos_diff])
    return pp.moving_average(flux_curve, 3)


def pick_onsets(osf, low, high, min_gap=8, rel_thr=0.12):
    local_mean = pp.moving_average(osf, 61)
    threshold = np.maximum(rel_thr * osf.max(), 1.5 * local_mean)
    candidates = [
        idx
        for idx in range(max(low, 1), min(high, len(osf) - 1))
        if osf[idx] > osf[idx - 1] and osf[idx] >= osf[idx + 1] and osf[idx] > threshold[idx]
    ]
    selected = []
    for idx in sorted(candidates, key=lambda j: -osf[j]):
        if all(abs(idx - kept) >= min_gap for kept in selected):
            selected.append(idx)
    return np.array(sorted(selected), dtype=int)


def compute_ioi_cv(onset_times):
    if len(onset_times) < 2:
        return 0.0
    intervals = np.diff(onset_times)
    return intervals.std() / (intervals.mean() + EPS)


def compute_burst_duration_cv(segments, hop_s):
    durations = np.array([end - start for start, end in segments]) * hop_s
    return durations.std() / (durations.mean() + EPS)


def compute_duty_cycle(active_mask, start, end, hop_s):
    active_dur = active_mask.sum() * hop_s
    span_dur = (end - start) * hop_s
    return active_dur / (span_dur + EPS)


def compute_envelope_period(env, start, end, hop_s):
    span_env = env[start:end]
    num_frames = len(span_env)
    if num_frames * hop_s < 0.6:
        return 0.0
    corr = pp.autocorr(span_env - span_env.mean())
    min_lag = int(0.12 / hop_s)
    max_lag = min(int(1.5 / hop_s), num_frames // 2)
    strength, lag = pp.periodic_peak(corr, min_lag, max_lag)
    return lag * hop_s if strength > 0.2 else 0.0


def extract(ctx):
    osf = onset_strength(ctx)
    onsets = pick_onsets(osf, ctx.start - 3, ctx.end)
    ctx.onsets = onsets
    onset_times = onsets * ctx.hop_s

    features = {
        "tp_onset_count": min(len(onsets), 40),
        "tp_ioi_cv": compute_ioi_cv(onset_times),
        "tp_burst_dur_cv": compute_burst_duration_cv(ctx.segments, ctx.hop_s),
        "tp_duty_cycle": compute_duty_cycle(ctx.active, ctx.start, ctx.end, ctx.hop_s),
        "tp_env_period": compute_envelope_period(ctx.env, ctx.start, ctx.end, ctx.hop_s),
    }
    return {name: float(value) for name, value in features.items()}
