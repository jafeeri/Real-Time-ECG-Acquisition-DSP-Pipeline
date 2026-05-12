"""Heart-rate and HRV time-domain metrics."""

import numpy as np


def rr_intervals_ms(r_locs: np.ndarray, fs: float) -> np.ndarray:
    if len(r_locs) < 2:
        return np.array([])
    return np.diff(r_locs) / fs * 1000.0


def bpm_from_rr(rr_ms: np.ndarray) -> float:
    if len(rr_ms) == 0:
        return float("nan")
    return 60_000.0 / np.mean(rr_ms)


def bpm_window(r_locs: np.ndarray, fs: float, window_sec: float, current_idx: int) -> float:
    """BPM averaged over the last `window_sec` ending at sample `current_idx`."""
    if len(r_locs) < 2:
        return float("nan")
    start = current_idx - int(window_sec * fs)
    in_win = r_locs[(r_locs >= start) & (r_locs <= current_idx)]
    if len(in_win) < 2:
        return float("nan")
    return bpm_from_rr(rr_intervals_ms(in_win, fs))


def sdnn_ms(rr_ms: np.ndarray) -> float:
    return float(np.std(rr_ms, ddof=1)) if len(rr_ms) > 1 else float("nan")


def rmssd_ms(rr_ms: np.ndarray) -> float:
    if len(rr_ms) < 2:
        return float("nan")
    return float(np.sqrt(np.mean(np.diff(rr_ms) ** 2)))


def pnn50_pct(rr_ms: np.ndarray) -> float:
    if len(rr_ms) < 2:
        return float("nan")
    diffs = np.abs(np.diff(rr_ms))
    return 100.0 * np.sum(diffs > 50) / len(diffs)
