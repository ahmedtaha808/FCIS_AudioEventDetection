import numpy as np

from preprocessing import EPS

FEATURE_INFO = {
    "fd_rolloff85": "85% spectral roll-off (Hz): low for knocks and slams, high for glass and alarms.",
    "fd_flux_mean": "Mean spectral flux: low for steady tonal alarms, high for transient impacts.",
    "fd_tonal_ratio": "Tonality ratio: share of frame power in a 5-bin peak window (high for alarms).",
    "fd_slope": "Spectral slope (dB/kHz): steep negative for thuds, flatter for glass and alarms.",
    "fd_hf_energy_db": "High-frequency energy share (4-8 kHz, dB): separates glass shatter and slams from knocks.",
}


def compute_spectral_rolloff(power, freqs, total_power, ratio=0.85):
    cumulative = np.cumsum(power, axis=1) / total_power[:, None]
    return freqs[np.argmax(cumulative >= ratio, axis=1)].mean()


def compute_spectral_flux(mag, active_mask):
    norm_mag = mag / (np.linalg.norm(mag, axis=1, keepdims=True) + EPS)
    both_active = active_mask[1:] & active_mask[:-1]
    flux = np.sqrt(np.sum((norm_mag[1:] - norm_mag[:-1]) ** 2, axis=1))[both_active]
    return flux.mean() if len(flux) else 0.0


def compute_tonal_ratio(power, total_power):
    window_5 = power[:, :-4] + power[:, 1:-3] + power[:, 2:-2] + power[:, 3:-1] + power[:, 4:]
    return (window_5.max(axis=1) / total_power).mean()


def compute_spectral_slope(mean_power, freqs):
    band_mask = (freqs >= 100.0) & (freqs <= 7900.0)
    freq_khz = freqs[band_mask] / 1000.0
    power_db = 10.0 * np.log10(mean_power[band_mask] + EPS)
    centered_f = freq_khz - freq_khz.mean()
    return np.sum(centered_f * (power_db - power_db.mean())) / (np.sum(centered_f ** 2) + EPS)


def compute_hf_energy_db(mean_power, freqs, cutoff_hz=4000.0):
    total_energy = mean_power.sum() + EPS
    hf_energy = mean_power[freqs >= cutoff_hz].sum()
    return max(10.0 * np.log10(hf_energy / total_energy + 1e-6), -60.0)


def extract(ctx):
    active_power = ctx.power[ctx.active]
    total_power = active_power.sum(axis=1) + EPS
    mean_power = active_power.mean(axis=0)

    features = {
        "fd_rolloff85": compute_spectral_rolloff(active_power, ctx.freqs, total_power),
        "fd_flux_mean": compute_spectral_flux(ctx.mag, ctx.active),
        "fd_tonal_ratio": compute_tonal_ratio(active_power, total_power),
        "fd_slope": compute_spectral_slope(mean_power, ctx.freqs),
        "fd_hf_energy_db": compute_hf_energy_db(mean_power, ctx.freqs),
    }
    return {name: float(value) for name, value in features.items()}
