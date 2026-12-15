import numpy as np

from preprocessing import EPS, FRAME_LEN, HOP

FEATURE_INFO = {
    "td_crest_db": "Peak-to-RMS crest factor (dB): high for impulsive hits, low for sustained alarms.",
    "td_log_kurtosis": "Log waveform kurtosis: measures amplitude spikiness (sharp impacts vs steady tones).",
    "td_log_decay_ms": "Log 20 dB decay time (ms): fast for knocks and footsteps, longer for slams and glass.",
    "td_env_cv": "Envelope coefficient of variation: amplitude modulation across active frames.",
    "td_energy_entropy": "Normalized energy entropy: concentrated burst (low) vs spread over time (high).",
}


def compute_crest_factor_db(segment):
    rms = np.sqrt(np.mean(segment ** 2) + EPS)
    peak = np.max(np.abs(segment)) + EPS
    return 20.0 * np.log10(peak / rms)


def compute_log_kurtosis(segment):
    centered = segment - segment.mean()
    variance = np.mean(centered ** 2) + EPS
    kurtosis = np.mean(centered ** 4) / (variance ** 2)
    return np.log10(kurtosis + EPS)


def compute_log_decay_ms(env_db, peak_frame, hop_s):
    after_peak = env_db[peak_frame:]
    below_20db = np.flatnonzero(after_peak < -20.0)
    decay_frames = below_20db[0] if len(below_20db) else len(after_peak)
    return np.log10(1.0 + decay_frames * hop_s * 1000.0)


def compute_envelope_cv(env, active_mask):
    active_env = env[active_mask]
    return active_env.std() / (active_env.mean() + EPS)


def compute_energy_entropy(env, start, end):
    span_env = env[start:end]
    num_frames = len(span_env)
    if num_frames <= 1:
        return 0.0
    energy_prob = (span_env ** 2) / (np.sum(span_env ** 2) + EPS)
    return -np.sum(energy_prob * np.log2(energy_prob + EPS)) / np.log2(num_frames)


def extract(ctx):
    sample_start = ctx.start * HOP
    sample_end = min(len(ctx.x), ctx.end * HOP + FRAME_LEN)
    active_segment = ctx.x[sample_start:sample_end]

    features = {
        "td_crest_db": compute_crest_factor_db(active_segment),
        "td_log_kurtosis": compute_log_kurtosis(active_segment),
        "td_log_decay_ms": compute_log_decay_ms(ctx.env_db, ctx.peak_frame, ctx.hop_s),
        "td_env_cv": compute_envelope_cv(ctx.env, ctx.active),
        "td_energy_entropy": compute_energy_entropy(ctx.env, ctx.start, ctx.end),
    }
    return {name: float(value) for name, value in features.items()}
