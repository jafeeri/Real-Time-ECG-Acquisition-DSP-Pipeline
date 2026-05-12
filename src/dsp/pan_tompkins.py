"""Pan-Tompkins R-peak detector (Python port).

Pipeline:
    qrs_band -> derivative -> squaring -> moving-window integration
    -> adaptive thresholding (SPKI/NPKI) with 200 ms hard refractory
       and 200–360 ms T-wave discrimination by slope.

Returns indices in the *original* (display-filtered) signal coordinates.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from src import config


def _moving_window_integration(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x
    kernel = np.ones(win) / win
    return np.convolve(x, kernel, mode="same")


def _map_to_ecg_peak(ecg: np.ndarray, mwi_idx: int, fs: float) -> int:
    """Map a peak found in the MWI back to the local maximum in the ECG."""
    radius = int(round(0.05 * fs))
    left = max(0, mwi_idx - radius)
    right = min(len(ecg), mwi_idx + radius + 1)
    return left + int(np.argmax(ecg[left:right]))


def detect_r_peaks(ecg_qrs: np.ndarray, ecg_display: np.ndarray, fs: float) -> np.ndarray:
    """
    Parameters
    ----------
    ecg_qrs     : signal after 5-15 Hz bandpass (used by Pan-Tompkins front end)
    ecg_display : the display-filtered ECG (used to refine peak indices)
    fs          : sampling frequency

    Returns
    -------
    np.ndarray of integer R-peak indices into `ecg_display`.
    """
    if len(ecg_qrs) < int(2 * fs):
        return np.array([], dtype=int)

    # 1. derivative — 5-point central difference scaled by Fs/8
    diff = np.convolve(ecg_qrs, np.array([1, 2, 0, -2, -1]) * (fs / 8.0), mode="same")
    # 2. squaring
    sq = diff ** 2
    # 3. moving window integration (~150 ms)
    mwi = _moving_window_integration(sq, int(round(0.15 * fs)))

    refract_hard = int(round(config.REFRACTORY_HARD_MS / 1000.0 * fs))
    refract_soft = int(round(config.REFRACTORY_SOFT_MS / 1000.0 * fs))

    # 4. learning phase — first 2 s
    train_end = min(len(mwi), int(2 * fs))
    train_peaks, _ = find_peaks(mwi[:train_end], distance=int(0.2 * fs))
    if len(train_peaks) == 0:
        spki = float(np.max(mwi[:train_end]))
        npki = float(np.mean(mwi[:train_end]))
    else:
        amps = mwi[train_peaks]
        med = float(np.median(amps))
        big = amps[amps >= med]
        small = amps[amps < med]
        spki = float(np.mean(big)) if len(big) else float(amps.max())
        npki = float(np.mean(small)) if len(small) else spki * 0.1

    # 5. candidates over the full record
    cand_locs, _ = find_peaks(mwi, distance=int(0.2 * fs))

    r_locs: list[int] = []
    rr_buf: list[int] = []
    last_r = -10**9

    for idx in cand_locs:
        amp = mwi[idx]
        thr_sig = npki + 0.25 * (spki - npki)
        thr_noise = 0.5 * thr_sig

        # Searchback: missed beat?
        if r_locs and (idx - last_r) > int(1.66 * (np.mean(rr_buf) if rr_buf else fs)):
            gap_start = last_r + refract_hard
            gap_end = idx - 1
            if gap_end > gap_start:
                seg = mwi[gap_start:gap_end]
                rel = int(np.argmax(seg))
                sb_amp = seg[rel]
                if sb_amp > thr_noise:
                    sb_ecg = _map_to_ecg_peak(ecg_display, gap_start + rel, fs)
                    if sb_ecg - last_r >= refract_hard:
                        r_locs.append(sb_ecg)
                        spki = 0.125 * sb_amp + 0.875 * spki
                        rr_buf.append(sb_ecg - last_r)
                        rr_buf = rr_buf[-8:]
                        last_r = sb_ecg

        # Main classification
        if amp >= thr_sig:
            ecg_r = _map_to_ecg_peak(ecg_display, idx, fs)

            # Hard refractory in ECG coords
            if ecg_r - last_r < refract_hard:
                npki = 0.125 * amp + 0.875 * npki
                continue

            # T-wave discrimination
            if r_locs and (ecg_r - last_r) < refract_soft:
                lo = max(0, ecg_r - 5)
                hi = min(len(ecg_display), ecg_r + 6)
                slope_curr = float(np.max(np.abs(np.diff(ecg_display[lo:hi]))))

                lo = max(0, last_r - 5)
                hi = min(len(ecg_display), last_r + 6)
                slope_prev = float(np.max(np.abs(np.diff(ecg_display[lo:hi]))))

                if slope_curr < 0.5 * slope_prev:
                    npki = 0.125 * amp + 0.875 * npki
                    continue

            r_locs.append(ecg_r)
            spki = 0.125 * amp + 0.875 * spki
            if len(r_locs) > 1:
                rr_buf.append(r_locs[-1] - r_locs[-2])
                rr_buf = rr_buf[-8:]
            last_r = ecg_r

        elif amp > thr_noise:
            npki = 0.125 * amp + 0.875 * npki

    return np.unique(np.asarray(r_locs, dtype=int))
