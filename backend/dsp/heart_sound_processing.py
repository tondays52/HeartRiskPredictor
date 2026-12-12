"""
DSP Processing for Laptop / Mobile Microphone Heart Sounds (PCG)
Converts raw audio to a mel-spectrogram & clinical acoustic features in real time (< 50 ms).
"""
import math
import numpy as np
import cv2
from scipy import signal


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 64, fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    """Pure-NumPy Slaney-style mel filterbank (avoids slow librosa/numba JIT overhead)."""
    if fmax is None:
        fmax = sr / 2.0
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)

    mel_min = _hz_to_mel(np.array([fmin]))[0]
    mel_max = _hz_to_mel(np.array([fmax]))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        if f_center > f_left:
            up = (fft_freqs - f_left) / (f_center - f_left)
        else:
            up = np.zeros_like(fft_freqs)
        if f_right > f_center:
            down = (f_right - fft_freqs) / (f_right - f_center)
        else:
            down = np.zeros_like(fft_freqs)
        tri = np.maximum(0.0, np.minimum(up, down))
        # Area normalization
        enorm = 2.0 / max(f_right - f_left, 1e-8)
        fb[m] = tri * enorm
    return fb


def _fast_mel_spectrogram(y: np.ndarray, sr: int, n_mels: int = 64, n_fft: int = 512, hop_length: int = 256) -> np.ndarray:
    """Compute power mel-spectrogram in dB using SciPy STFT + NumPy mel filterbank."""
    _, _, Zxx = signal.stft(y, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop_length, boundary="zeros")
    power_spec = np.abs(Zxx) ** 2
    mel_basis = _mel_filterbank(sr, n_fft, n_mels=n_mels)
    mel_spec = mel_basis @ power_spec
    ref = float(np.max(mel_spec))
    if ref <= 1e-12:
        return np.zeros((n_mels, max(1, mel_spec.shape[1])), dtype=np.float32)
    mel_db = 10.0 * np.log10(np.maximum(mel_spec, 1e-10) / ref)
    return np.clip(mel_db, -80.0, 0.0).astype(np.float32)


def process_laptop_heart_sound(audio_data, sample_rate, target_fs=2000, duration=5, target_shape=(64, 157)):
    """
    Process laptop/mobile microphone audio to extract mel-spectrogram and PCG features in real time.

    Args:
        audio_data: Raw audio samples (1D array-like)
        sample_rate: Original sampling rate (Hz)
        target_fs: Target sampling frequency (Hz)
        duration: Desired duration (seconds)
        target_shape: Output spectrogram (height_mels, width_time_steps)

    Returns:
        mel_resized: Preprocessed mel-spectrogram (H, W, 1) for 2D-CNN input
        features: Dictionary of finite, JSON-safe acoustic & timing features
    """
    if audio_data is None:
        return None, None
    audio_np = np.asarray(audio_data, dtype=np.float32).flatten()
    if audio_np.size == 0 or not sample_rate or sample_rate <= 0:
        return None, None

    # Replace any non-finite samples and remove DC offset
    audio_np = np.nan_to_num(audio_np, nan=0.0, posinf=0.0, neginf=0.0)
    audio_np = audio_np - float(np.mean(audio_np))

    # 1. Fast polyphase resampling to target_fs
    if int(sample_rate) != int(target_fs):
        g = math.gcd(int(sample_rate), int(target_fs))
        up = int(target_fs) // g
        down = int(sample_rate) // g
        audio_resampled = signal.resample_poly(audio_np, up, down).astype(np.float32)
    else:
        audio_resampled = audio_np

    # 2. Trim or pad to desired duration
    target_length = int(target_fs * duration)
    if len(audio_resampled) < target_length:
        audio_resampled = np.pad(audio_resampled, (0, target_length - len(audio_resampled)))
    else:
        audio_resampled = audio_resampled[:target_length]

    # 3. Bandpass filter (20 Hz - 400 Hz) to isolate S1/S2 heart sounds & murmurs
    nyquist = target_fs / 2.0
    low_hz = min(20.0, nyquist * 0.1)
    high_hz = min(400.0, nyquist * 0.9)
    if high_hz > low_hz > 0 and len(audio_resampled) > 30:
        b, a = signal.butter(4, [low_hz / nyquist, high_hz / nyquist], btype='band')
        filtered = signal.filtfilt(b, a, audio_resampled).astype(np.float32)
    else:
        filtered = audio_resampled

    # 4. Phase-preserving spectral subtraction (fixes prior phase destruction bug)
    noise_samples = min(len(filtered), int(0.5 * target_fs))
    noise_floor_rms = float(np.sqrt(np.mean(filtered[:noise_samples] ** 2))) if noise_samples > 0 else 0.0
    if noise_samples > 0 and np.max(np.abs(filtered)) > 1e-8:
        noise_mag = float(np.mean(np.abs(np.fft.rfft(filtered[:noise_samples])))) * 0.5
        fft_complex = np.fft.rfft(filtered)
        mag = np.abs(fft_complex)
        phase = np.angle(fft_complex)
        clean_mag = np.maximum(mag - noise_mag, 0.0)
        filtered = np.fft.irfft(clean_mag * np.exp(1j * phase), n=len(filtered)).astype(np.float32)
    else:
        noise_mag = 0.0

    # Normalize amplitude for stable envelope & CNN input
    max_amp = float(np.max(np.abs(filtered)))
    if max_amp > 1e-8:
        filtered_norm = filtered / max_amp
    else:
        filtered_norm = filtered

    # 5. Normalized Shannon Energy Envelope (isolates S1 & S2 acoustic peaks)
    sq = np.square(filtered_norm)
    envelope = sq * np.log1p(sq)
    # Smooth envelope with 40 ms moving average
    win = max(3, int(0.04 * target_fs))
    envelope_smooth = np.convolve(envelope, np.ones(win, dtype=np.float32) / win, mode='same')

    # 6. Compute Mel-Spectrogram on filtered PCG audio (matching CinC 2016 training pipeline)
    n_mels, n_steps = int(target_shape[0]), int(target_shape[1])
    mel_db = _fast_mel_spectrogram(filtered_norm, sr=target_fs, n_mels=n_mels, n_fft=512, hop_length=128)
    mel_resized = cv2.resize(mel_db, (n_steps, n_mels), interpolation=cv2.INTER_AREA)
    mel_resized = mel_resized[..., np.newaxis].astype(np.float32)

    # 7. Spectral centroid via vectorized rFFT (fast & exact)
    spec_mag = np.abs(np.fft.rfft(filtered_norm))
    freqs = np.fft.rfftfreq(len(filtered_norm), d=1.0 / target_fs)
    mag_sum = float(np.sum(spec_mag))
    centroid = float(np.sum(freqs * spec_mag) / mag_sum) if mag_sum > 1e-9 else 150.0

    # 8. Acoustic heart rate & S1/S2 interval estimates
    hr_bpm, s1_int_ms, s2_int_ms = estimate_pcg_timing(envelope_smooth, target_fs)
    snr_db = compute_snr(filtered, noise_floor_rms)

    features = {
        'heart_rate_bpm': round(float(hr_bpm), 2),
        's1_interval_mean_ms': round(float(s1_int_ms), 2) if s1_int_ms is not None else None,
        's2_interval_mean_ms': round(float(s2_int_ms), 2) if s2_int_ms is not None else None,
        'snr_estimate': round(float(snr_db), 2),
        'mean_spectral_centroid': round(float(centroid), 2),
        'signal_duration_sec': float(duration),
    }

    return mel_resized, features


def estimate_pcg_timing(envelope, fs):
    """Estimate heart rate and cardiac cycle timing from smoothed Shannon energy envelope."""
    std_env = float(np.std(envelope))
    if std_env <= 1e-12:
        return 72.0, None, None

    # Primary cycle detection (refractory >= 0.45s avoids double-counting S1 and S2 as separate beats)
    peaks, _ = signal.find_peaks(envelope, distance=max(1, int(fs * 0.45)), height=float(np.mean(envelope) + 0.5 * std_env))
    if len(peaks) < 2:
        return 72.0, None, None

    rr_ms = np.diff(peaks) / fs * 1000.0
    valid_rr = rr_ms[(rr_ms >= 333.0) & (rr_ms <= 1600.0)]
    if len(valid_rr) == 0:
        valid_rr = rr_ms
    mean_rr = float(np.mean(valid_rr))
    hr = 60000.0 / mean_rr if mean_rr > 0 else 72.0
    hr = float(np.clip(hr, 35.0, 200.0))

    # Secondary S2 peaks ~220-420ms after S1
    systolic_intervals = []
    for p in peaks:
        s_start = p + int(0.18 * fs)
        s_end = min(len(envelope), p + int(0.45 * fs))
        if s_end > s_start + 2:
            sub = envelope[s_start:s_end]
            s2_idx = s_start + int(np.argmax(sub))
            if envelope[s2_idx] > float(np.mean(envelope)):
                systolic_intervals.append((s2_idx - p) / fs * 1000.0)

    s1_int = mean_rr
    s2_int = float(np.mean(systolic_intervals)) if systolic_intervals else None
    return hr, s1_int, s2_int


def estimate_heart_rate_from_envelope(envelope, fs):
    """Backward-compatible wrapper."""
    hr, _, _ = estimate_pcg_timing(envelope, fs)
    return hr


def compute_snr(signal_clean, noise_rms):
    """Compute finite, bounded SNR estimate in dB."""
    sig_power = float(np.mean(np.square(signal_clean)))
    if sig_power <= 1e-15:
        return 0.0
    noise_power = float(noise_rms ** 2)
    if noise_power <= 1e-15:
        # Estimate noise floor from quietest 20% energy frames
        sq = np.sort(np.square(signal_clean))
        noise_power = max(1e-12, float(np.mean(sq[:max(1, len(sq) // 5)])))
    snr = 10.0 * math.log10(max(sig_power / noise_power, 1e-6))
    return float(np.clip(snr, -20.0, 60.0))
