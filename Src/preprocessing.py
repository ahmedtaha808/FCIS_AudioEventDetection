import struct
from types import SimpleNamespace

import numpy as np

TARGET_SR = 16000
N_FFT = 512
HOP = 160
FRAME_LEN = 400
EPS = 1e-12
MAX_SECONDS = 20

_BITREV_CACHE = {}


class SilentSignal(ValueError):
    pass


def read_wav(path):
    with open(path, "rb") as file_handle:
        buffer = file_handle.read()
    if len(buffer) < 12 or buffer[:4] != b"RIFF" or buffer[8:12] != b"WAVE":
        raise ValueError("Not a RIFF/WAVE file: %s" % path)

    pos = 12
    fmt = None
    data = None
    while pos + 8 <= len(buffer):
        chunk_id = buffer[pos:pos + 4]
        chunk_size = struct.unpack("<I", buffer[pos + 4:pos + 8])[0]
        body = buffer[pos + 8:pos + 8 + chunk_size]
        if chunk_id == b"fmt ":
            tag, channels, sample_rate, _, _, bits_per_sample = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and len(body) >= 26:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, channels, sample_rate, bits_per_sample)
        elif chunk_id == b"data":
            data = body
            break
        pos += 8 + chunk_size + (chunk_size & 1)

    if fmt is None or data is None:
        raise ValueError("Corrupt WAV (missing fmt/data chunk): %s" % path)

    tag, channels, sample_rate, bits_per_sample = fmt
    sample_width = bits_per_sample // 8
    data = data[:len(data) - len(data) % (sample_width * channels)]

    if tag == 1 and bits_per_sample == 8:
        samples = (np.frombuffer(data, np.uint8).astype(np.float64) - 128.0) / 128.0
    elif tag == 1 and bits_per_sample == 16:
        samples = np.frombuffer(data, "<i2").astype(np.float64) / 32768.0
    elif tag == 1 and bits_per_sample == 24:
        raw_bytes = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.int32)
        values = raw_bytes[:, 0] | (raw_bytes[:, 1] << 8) | (raw_bytes[:, 2] << 16)
        values = np.where(values & 0x800000, values - 0x1000000, values)
        samples = values.astype(np.float64) / 8388608.0
    elif tag == 1 and bits_per_sample == 32:
        samples = np.frombuffer(data, "<i4").astype(np.float64) / 2147483648.0
    elif tag == 3 and bits_per_sample == 32:
        samples = np.frombuffer(data, "<f4").astype(np.float64)
    elif tag == 3 and bits_per_sample == 64:
        samples = np.frombuffer(data, "<f8").astype(np.float64)
    else:
        raise ValueError("Unsupported WAV encoding (tag=%d, bits=%d)" % (tag, bits_per_sample))

    mono_signal = samples.reshape(-1, channels).mean(axis=1)
    return mono_signal, sample_rate


def hann(length):
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(length) / length)


def _bit_reverse(length):
    if length not in _BITREV_CACHE:
        num_bits = length.bit_length() - 1
        indices = np.arange(length)
        reversed_idx = np.zeros(length, dtype=np.int64)
        for bit in range(num_bits):
            reversed_idx |= ((indices >> bit) & 1) << (num_bits - 1 - bit)
        _BITREV_CACHE[length] = reversed_idx
    return _BITREV_CACHE[length]


def fft(signal):
    data = np.asarray(signal, dtype=np.complex128)
    length = data.shape[-1]
    if length & (length - 1):
        raise ValueError("FFT length must be a power of two")

    data = data[..., _bit_reverse(length)]
    leading_shape = data.shape[:-1]
    stage_size = 2
    while stage_size <= length:
        half_size = stage_size // 2
        twiddles = np.exp(-2j * np.pi * np.arange(half_size) / stage_size)
        data = data.reshape(leading_shape + (length // stage_size, stage_size))
        even = data[..., :half_size]
        odd = data[..., half_size:] * twiddles
        data = np.concatenate([even + odd, even - odd], axis=-1)
        stage_size *= 2
    return data.reshape(leading_shape + (length,))


def ifft(spectrum):
    data = np.asarray(spectrum, dtype=np.complex128)
    return np.conj(fft(np.conj(data))) / data.shape[-1]


def next_pow2(value):
    return 1 << max(0, int(value - 1).bit_length())


def frame_signal(signal, frame_len, hop, n_frames=None):
    if n_frames is None:
        n_frames = 1 + int(np.ceil(max(len(signal) - frame_len, 0) / hop))
    required_len = (n_frames - 1) * hop + frame_len
    if len(signal) < required_len:
        signal = np.pad(signal, (0, required_len - len(signal)))
    frame_indices = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    return signal[frame_indices]


def stft(signal, n_fft=N_FFT, hop=HOP, n_frames=None):
    frames = frame_signal(signal, n_fft, hop, n_frames) * hann(n_fft)
    return fft(frames)[:, :n_fft // 2 + 1]


def istft(spectrogram, length, n_fft=N_FFT, hop=HOP):
    full_spec = np.concatenate([spectrogram, np.conj(spectrogram[:, -2:0:-1])], axis=1)
    window = hann(n_fft)
    frames = ifft(full_spec).real * window
    n_frames = spectrogram.shape[0]
    output = np.zeros((n_frames - 1) * hop + n_fft)
    norm = np.zeros_like(output)
    for idx in range(n_frames):
        start = idx * hop
        output[start:start + n_fft] += frames[idx]
        norm[start:start + n_fft] += window ** 2
    output /= np.maximum(norm, 1e-3)
    if len(output) < length:
        output = np.pad(output, (0, length - len(output)))
    return output[:length]


def moving_average(values, window_size):
    window_size = max(1, int(window_size))
    if window_size == 1:
        return np.array(values, dtype=np.float64)
    cumsum = np.concatenate([[0.0], np.cumsum(values)])
    indices = np.arange(len(values))
    low = np.clip(indices - window_size // 2, 0, len(values))
    high = np.clip(indices - window_size // 2 + window_size, 0, len(values))
    return (cumsum[high] - cumsum[low]) / np.maximum(high - low, 1)


def autocorr(values):
    length = len(values)
    fft_len = next_pow2(2 * length)
    spectrum = fft(np.pad(values, (0, fft_len - length)))
    corr = ifft(np.abs(spectrum) ** 2).real[:length]
    return corr / (corr[0] + EPS)


def periodic_peak(corr, min_lag, max_lag):
    max_lag = min(max_lag, len(corr) - 1)
    if max_lag <= 1:
        return 0.0, 0
    negatives = np.flatnonzero(corr[1:max_lag] < 0)
    if len(negatives) == 0:
        return 0.0, 0
    start = max(negatives[0] + 1, min_lag)
    if start >= max_lag:
        return 0.0, 0
    peak_lag = int(np.argmax(corr[start:max_lag + 1])) + start
    return float(max(corr[peak_lag], 0.0)), peak_lag


def find_segments(mask, min_gap, min_len):
    active_idx = np.flatnonzero(mask)
    if len(active_idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(active_idx) > min_gap)
    starts = np.concatenate([[active_idx[0]], active_idx[breaks + 1]])
    ends = np.concatenate([active_idx[breaks], [active_idx[-1]]]) + 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_len]


def _lowpass_fir(cutoff, num_taps=121):
    indices = np.arange(num_taps) - (num_taps - 1) / 2.0
    hamming = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(num_taps) / (num_taps - 1))
    impulse = np.sinc(2.0 * cutoff * indices) * hamming
    return impulse / impulse.sum()


def resample(signal, sample_rate, target_sr=TARGET_SR):
    if sample_rate == target_sr or len(signal) == 0:
        return signal
    if sample_rate > target_sr:
        fir = _lowpass_fir(0.45 * target_sr / sample_rate)
        signal = np.convolve(signal, fir, mode="same")
    out_len = int(round(len(signal) * target_sr / sample_rate))
    positions = np.arange(out_len) * sample_rate / target_sr
    return np.interp(positions, np.arange(len(signal)), signal)


def estimate_noise_psd(power, quiet_fraction=0.12):
    frame_energy = power.sum(axis=1)
    num_quiet = max(3, int(quiet_fraction * len(frame_energy)))
    return power[np.argsort(frame_energy)[:num_quiet]].mean(axis=0)


def spectral_denoise(signal, strength=1.0):
    if len(signal) < 3 * N_FFT:
        return signal, None
    padded = np.pad(signal, (N_FFT, N_FFT), mode="reflect")
    spec = stft(padded)
    power = np.abs(spec) ** 2
    noise_psd = moving_average(estimate_noise_psd(power), 5)
    frame_energy = power.sum(axis=1)
    loud_energy = np.sort(frame_energy)[-max(3, int(0.1 * len(frame_energy))):].mean()
    snr_db = 10.0 * np.log10(loud_energy / (noise_psd.sum() + EPS) + EPS)
    if snr_db > 30.0:
        return signal, snr_db

    alpha = 1.0 + strength * np.clip((30.0 - snr_db) / 10.0, 0.0, 2.5)
    clean_power = np.maximum(power - alpha * noise_psd[None, :], 0.04 * power)
    gain = np.sqrt(clean_power / (power + EPS))
    gain[1:-1] = (gain[:-2] + gain[1:-1] + gain[2:]) / 3.0
    denoised = istft(spec * gain, len(padded))[N_FFT:N_FFT + len(signal)]
    return denoised, snr_db


def add_noise(signal, snr_db, kind="white", rng=None):
    rng = rng or np.random.default_rng(0)
    noise = rng.standard_normal(len(signal))
    if kind == "pink":
        fft_len = next_pow2(len(noise))
        spectrum = fft(np.pad(noise, (0, fft_len - len(noise))))
        bins = np.arange(fft_len)
        bins = np.minimum(bins, fft_len - bins).astype(float)
        bins[0] = 1.0
        noise = ifft(spectrum / np.sqrt(bins)).real[:len(signal)]
    signal_power = np.mean(signal ** 2) + EPS
    noise_power = np.mean(noise ** 2) + EPS
    scale = np.sqrt(signal_power / (noise_power * 10.0 ** (snr_db / 10.0)))
    return signal + noise * scale


def preprocess(signal, sample_rate, denoise=True):
    processed = resample(np.asarray(signal, dtype=np.float64), sample_rate)
    processed = processed[:MAX_SECONDS * TARGET_SR]
    if len(processed) < 2 * N_FFT:
        processed = np.pad(processed, (0, 2 * N_FFT - len(processed)))
    processed = processed - processed.mean()
    peak = np.max(np.abs(processed))
    if peak < 1e-6:
        raise SilentSignal("The recording is silent.")
    processed = processed / peak
    snr_db = None
    if denoise:
        processed, snr_db = spectral_denoise(processed)
        processed = processed / (np.max(np.abs(processed)) + EPS)
    return processed, snr_db


def build_context(signal, sample_rate=TARGET_SR):
    ctx = SimpleNamespace(x=signal, sr=sample_rate, hop_s=HOP / sample_rate)
    spec = stft(signal)
    ctx.n_frames = spec.shape[0]
    ctx.mag = np.abs(spec)
    ctx.power = ctx.mag ** 2
    ctx.freqs = np.arange(N_FFT // 2 + 1) * sample_rate / N_FFT

    frames = frame_signal(signal, FRAME_LEN, HOP, ctx.n_frames)
    ctx.env = np.sqrt(np.mean(frames ** 2, axis=1))
    ctx.env_db = np.maximum(20.0 * np.log10(ctx.env / (ctx.env.max() + EPS) + 1e-5), -100.0)
    ctx.noise_floor_db = float(np.percentile(ctx.env_db, 10))

    threshold = max(ctx.noise_floor_db + 9.0, -40.0)
    segments = find_segments(ctx.env_db > threshold, min_gap=6, min_len=3)
    if not segments:
        top_frames = np.flatnonzero(ctx.env_db >= np.percentile(ctx.env_db, 90))
        segments = find_segments(np.isin(np.arange(ctx.n_frames), top_frames), 6, 1)
        if not segments:
            segments = [(0, ctx.n_frames)]

    ctx.segments = segments
    ctx.active = np.zeros(ctx.n_frames, dtype=bool)
    for start, end in segments:
        ctx.active[start:end] = True
    ctx.start = segments[0][0]
    ctx.end = segments[-1][1]
    ctx.peak_frame = int(np.argmax(ctx.env))
    ctx.peak_seg = next(
        ((s, e) for s, e in segments if s <= ctx.peak_frame < e),
        (ctx.peak_frame, ctx.peak_frame + 1),
    )
    return ctx
