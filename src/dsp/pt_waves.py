"""Simple time-window-based P, Q, S, T wave delineation around each R peak."""

import numpy as np


def detect_pqst(ecg: np.ndarray, r_locs: np.ndarray, fs: float) -> dict:
    """Locate P, Q, S, T fiducial points relative to each R peak.

    Returns a dict with keys p, q, s, t each holding an int ndarray of indices
    (-1 where the search window fell outside the signal).
    """
    n = len(ecg)
    p = np.full(len(r_locs), -1, dtype=int)
    q = np.full(len(r_locs), -1, dtype=int)
    s = np.full(len(r_locs), -1, dtype=int)
    t = np.full(len(r_locs), -1, dtype=int)

    for i, r in enumerate(r_locs):
        # P: local max 250–100 ms before R
        a, b = max(0, r - int(0.25 * fs)), max(0, r - int(0.10 * fs))
        if b > a:
            p[i] = a + int(np.argmax(ecg[a:b]))
        # Q: local min 60 ms before R
        a, b = max(0, r - int(0.06 * fs)), r
        if b > a:
            q[i] = a + int(np.argmin(ecg[a:b]))
        # S: local min 80 ms after R
        a, b = r, min(n, r + int(0.08 * fs))
        if b > a:
            s[i] = a + int(np.argmin(ecg[a:b]))
        # T: local max 150–400 ms after R
        a, b = min(n, r + int(0.15 * fs)), min(n, r + int(0.40 * fs))
        if b > a:
            t[i] = a + int(np.argmax(ecg[a:b]))

    return {"p": p, "q": q, "s": s, "t": t}


def median_beat(ecg: np.ndarray, r_locs: np.ndarray, fs: float, pre_ms=300, post_ms=500):
    """Return (time_axis_ms, median_beat_amplitude) — averaged single ECG cycle."""
    if len(r_locs) < 3:
        return np.array([]), np.array([])
    pre = int(pre_ms / 1000.0 * fs)
    post = int(post_ms / 1000.0 * fs)
    beats = []
    for r in r_locs:
        if r - pre < 0 or r + post > len(ecg):
            continue
        beats.append(ecg[r - pre : r + post])
    if not beats:
        return np.array([]), np.array([])
    arr = np.vstack(beats)
    med = np.median(arr, axis=0)
    t_ms = (np.arange(-pre, post) / fs) * 1000.0
    return t_ms, med
