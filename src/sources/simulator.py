"""Synthetic ECG generator — useful when neither hardware nor a dataset is available.

Builds each PQRST complex from sums of Gaussians (the McSharry-style
generator, simplified). Heart rate can be set per beat to simulate variability.
"""

from __future__ import annotations
import time
import numpy as np

from src.sources.base import ECGSource


def _ecg_template(fs: float, hr_bpm: float) -> np.ndarray:
    """One synthetic PQRST cycle at the given heart rate."""
    rr = 60.0 / hr_bpm
    n = int(rr * fs)
    t = np.linspace(0, rr, n, endpoint=False)
    # (center_s, amplitude, width_s)
    waves = [
        (0.20 * rr, 0.10, 0.025),   # P
        (0.42 * rr, -0.10, 0.012),  # Q
        (0.45 * rr, 1.00, 0.010),   # R
        (0.48 * rr, -0.20, 0.012),  # S
        (0.70 * rr, 0.30, 0.040),   # T
    ]
    sig = np.zeros_like(t)
    for c, a, w in waves:
        sig += a * np.exp(-((t - c) ** 2) / (2 * w ** 2))
    return sig


class SimulatorSource(ECGSource):
    name = "simulator"

    def __init__(self, fs: float = 360.0, base_hr: float = 72.0, hr_jitter: float = 4.0):
        self.fs = fs
        self.base_hr = base_hr
        self.hr_jitter = hr_jitter
        self._buffer = np.array([])
        self._t_start = None

    def start(self):
        self._t_start = time.monotonic()
        self._buffer = np.array([])

    def stop(self):
        self._t_start = None

    def _ensure(self, n_samples: int):
        while len(self._buffer) < n_samples:
            hr = self.base_hr + np.random.uniform(-self.hr_jitter, self.hr_jitter)
            self._buffer = np.concatenate([self._buffer, _ecg_template(self.fs, hr)])

    def read_chunk(self) -> np.ndarray:
        if self._t_start is None:
            return np.array([])
        elapsed = time.monotonic() - self._t_start
        target = int(elapsed * self.fs)
        target -= getattr(self, "_delivered", 0)
        if target <= 0:
            return np.array([])
        self._ensure(target)
        chunk = self._buffer[:target]
        self._buffer = self._buffer[target:]
        self._delivered = getattr(self, "_delivered", 0) + len(chunk)
        return chunk
