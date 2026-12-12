"""
DSP Processing for Laptop / Mobile Webcam PPG
Converts raw video frames or intensity samples to a clean PPG signal and extracts
clinical HRV & pulse-contour vascular biomarkers in real time.
"""
import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline


def process_webcam_ppg(video_frames, timestamps=None, target_fs=30):
    """
    Process webcam video frames to extract normalized PPG signal.

    Args:
        video_frames: List of frames (numpy arrays or scalar intensities) from webcam
        timestamps: Optional list of timestamps in seconds (if None, assume uniform)
        target_fs: Target sampling frequency (Hz)

    Returns:
        normalized_signal: Preprocessed PPG signal ready for HRV & CNN analysis
        uniform_times: Uniform time grid in seconds
    """
    if not video_frames:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    # 1. Extract green+red chrominance signal (green absorbs hemoglobin peak, red helps low-light)
    green_values = []
    for frame in video_frames:
        arr = np.asarray(frame)
        if arr.ndim == 3 and arr.shape[2] >= 2:
            # OpenCV BGR -> index 1 is Green, index 2 is Red
            green = float(arr[:, :, 1].mean()) * 0.75 + float(arr[:, :, 2].mean()) * 0.25
        else:
            green = float(arr.mean())
        green_values.append(green)

    green_signal = np.nan_to_num(np.array(green_values, dtype=np.float64), nan=0.0)
    n_frames = len(green_signal)
    if n_frames < 4:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    # 2. Handle timestamps safely (monotonically increasing for CubicSpline)
    if timestamps is None:
        timestamps = np.arange(n_frames, dtype=np.float64) / float(target_fs)
    else:
        timestamps = np.asarray(timestamps, dtype=np.float64)
        # Deduplicate or strictly enforce increasing timestamps
        _, unique_idx = np.unique(timestamps, return_index=True)
        unique_idx.sort()
        timestamps = timestamps[unique_idx]
        green_signal = green_signal[unique_idx]

    if len(timestamps) < 4:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    total_duration = float(timestamps[-1] - timestamps[0])
    n_target = max(int(round(total_duration * target_fs)), len(timestamps))
    uniform_times = np.linspace(timestamps[0], timestamps[-1], n_target)

    try:
        cs = CubicSpline(timestamps, green_signal, extrapolate=True)
        interpolated = cs(uniform_times)
    except Exception:
        interpolated = np.interp(uniform_times, timestamps, green_signal)

    interpolated = np.nan_to_num(interpolated, nan=float(np.mean(green_signal)))

    # 3. Detrend baseline wander
    detrended = signal.detrend(interpolated)

    # 4. Bandpass filter (0.65 Hz to 4.0 Hz for 39-240 BPM)
    nyquist = target_fs / 2.0
    if nyquist > 4.2 and len(detrended) > 27:
        b, a = signal.butter(4, [0.65 / nyquist, 4.0 / nyquist], btype='band')
        filtered = signal.filtfilt(b, a, detrended)
    else:
        filtered = detrended

    # 5. Normalize (zero mean, unit variance)
    std_val = float(np.std(filtered))
    if std_val > 1e-8:
        normalized = (filtered - np.mean(filtered)) / std_val
    else:
        normalized = filtered - np.mean(filtered)

    return normalized.astype(np.float32), uniform_times.astype(np.float32)


def extract_hrv_features(ppg_signal, fs=30):
    """
    Extract time-domain, frequency-domain (LF/HF), and pulse-morphology HRV biomarkers.
    """
    ppg_arr = np.asarray(ppg_signal, dtype=np.float64)
    if len(ppg_arr) < max(10, int(fs * 2)):
        return None

    std_val = float(np.std(ppg_arr))
    if std_val <= 1e-8:
        return None

    # Adaptive prominence + minimum physiological peak separation (0.33s => max 180 BPM)
    peaks, props = signal.find_peaks(
        ppg_arr,
        distance=max(1, int(fs * 0.33)),
        prominence=std_val * 0.45,
        height=std_val * 0.2,
    )

    if len(peaks) < 3:
        return None

    # RR intervals in ms + ectopic/artifact filtering (300 - 2000 ms)
    rr_raw = np.diff(peaks) / float(fs) * 1000.0
    valid_mask = (rr_raw >= 300.0) & (rr_raw <= 2000.0)
    rr_intervals = rr_raw[valid_mask] if np.sum(valid_mask) >= 2 else rr_raw

    mean_rr = float(np.mean(rr_intervals))
    hr_bpm = 60000.0 / mean_rr if mean_rr > 0 else 72.0
    sdnn_ms = float(np.std(rr_intervals))
    rr_diffs = np.diff(rr_intervals) if len(rr_intervals) > 1 else np.array([0.0])
    rmssd_ms = float(np.sqrt(np.mean(rr_diffs ** 2)))
    pnn50_pct = float(np.sum(np.abs(rr_diffs) > 50.0) / max(len(rr_diffs), 1) * 100.0)

    # Frequency-domain LF/HF ratio via Welch PSD on interpolated tachogram (4 Hz)
    lf_hf_ratio = 1.2
    if len(rr_intervals) >= 6:
        try:
            rr_times = np.cumsum(rr_intervals) / 1000.0
            rr_times = rr_times - rr_times[0]
            if rr_times[-1] >= 4.0:
                fs_rr = 4.0
                t_grid = np.arange(0.0, rr_times[-1], 1.0 / fs_rr)
                rr_interp = np.interp(t_grid, rr_times, rr_intervals)
                rr_interp = signal.detrend(rr_interp)
                freqs, psd = signal.welch(rr_interp, fs=fs_rr, nperseg=min(len(rr_interp), 64))
                lf_power = float(np.trapezoid(psd[(freqs >= 0.04) & (freqs < 0.15)], freqs[(freqs >= 0.04) & (freqs < 0.15)])) if hasattr(np, "trapezoid") else float(np.trapz(psd[(freqs >= 0.04) & (freqs < 0.15)], freqs[(freqs >= 0.04) & (freqs < 0.15)]))
                hf_power = float(np.trapezoid(psd[(freqs >= 0.15) & (freqs <= 0.40)], freqs[(freqs >= 0.15) & (freqs <= 0.40)])) if hasattr(np, "trapezoid") else float(np.trapz(psd[(freqs >= 0.15) & (freqs <= 0.40)], freqs[(freqs >= 0.15) & (freqs <= 0.40)]))
                if hf_power > 1e-9:
                    lf_hf_ratio = float(np.clip(lf_power / hf_power, 0.1, 10.0))
        except Exception:
            pass

    # Pulse wave contour morphology (Reflection Index & Stiffness Index proxy)
    reflection_index = 0.45
    stiffness_index = 7.5
    try:
        beat_ratios = []
        peak_delays = []
        for idx in range(len(peaks) - 1):
            p0, p1 = peaks[idx], peaks[idx + 1]
            beat = ppg_arr[p0:p1]
            if len(beat) >= 8:
                sys_amp = float(beat[0] - np.min(beat))
                # Look for diastolic dicrotic peak in 25%-65% of cardiac cycle
                s_idx = int(len(beat) * 0.25)
                e_idx = int(len(beat) * 0.65)
                if e_idx > s_idx and sys_amp > 1e-6:
                    sub = beat[s_idx:e_idx]
                    dia_rel = int(np.argmax(sub))
                    dia_amp = float(sub[dia_rel] - np.min(beat))
                    beat_ratios.append(np.clip(dia_amp / sys_amp, 0.1, 0.95))
                    dt_sec = (s_idx + dia_rel) / float(fs)
                    if dt_sec > 0.08:
                        peak_delays.append(1.70 / dt_sec)  # assume standard 1.70m height proxy
        if beat_ratios:
            reflection_index = float(np.mean(beat_ratios))
        if peak_delays:
            stiffness_index = float(np.clip(np.mean(peak_delays), 4.0, 20.0))
    except Exception:
        pass

    # Signal Quality Index (0 to 1) from cardiac spectral concentration
    sqi = 0.75
    try:
        freqs_s, psd_s = signal.welch(ppg_arr, fs=float(fs), nperseg=min(len(ppg_arr), 128))
        cardiac_band = (freqs_s >= 0.65) & (freqs_s <= 3.5)
        total_p = float(np.sum(psd_s))
        if total_p > 1e-12:
            sqi = float(np.clip(np.sum(psd_s[cardiac_band]) / total_p, 0.0, 1.0))
    except Exception:
        pass

    return {
        'heart_rate_bpm': round(hr_bpm, 2),
        'sdnn_ms': round(sdnn_ms, 2),
        'rmssd_ms': round(rmssd_ms, 2),
        'pnn50_pct': round(pnn50_pct, 2),
        'lf_hf_ratio': round(lf_hf_ratio, 3),
        'reflection_index': round(reflection_index, 3),
        'stiffness_index': round(stiffness_index, 2),
        'sqi': round(sqi, 3),
        'num_peaks': int(len(peaks)),
    }
