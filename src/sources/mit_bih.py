"""Stream MIT-BIH records as if they were arriving live.

Uses the `wfdb` package — it transparently downloads records from PhysioNet on
first use and caches them under ./data/mitdb. Default record is 100 (the same
one Qanta used in the MATLAB version).
"""

from __future__ import annotations
import os
import time

import numpy as np

from src.sources.base import ECGSource


class MITBIHSource(ECGSource):
    name = "mit-bih"

    def __init__(self, record: str = "100", data_dir: str = "data/mitdb",
                 speed: float = 1.0, lead: int = 0):
        self.record = record
        self.data_dir = data_dir
        self.speed = speed       # 1.0 = realtime, 2.0 = twice as fast, etc.
        self.lead = lead
        self._signal: np.ndarray | None = None
        self._t_start: float | None = None
        self._cursor = 0         # next sample index to deliver
        self._loaded = False

    def _load(self):
        import wfdb
        os.makedirs(self.data_dir, exist_ok=True)
        # Try cached local copy first; otherwise pull from PhysioNet.
        local = os.path.join(self.data_dir, self.record)
        if os.path.isfile(local + ".dat") and os.path.isfile(local + ".hea"):
            rec = wfdb.rdrecord(local)
        else:
            rec = wfdb.rdrecord(self.record, pn_dir="mitdb")
            wfdb.wrsamp(self.record, fs=int(rec.fs), units=rec.units,
                        sig_name=rec.sig_name, p_signal=rec.p_signal,
                        fmt=["16"] * rec.n_sig, write_dir=self.data_dir)
        self.fs = float(rec.fs)
        self._signal = rec.p_signal[:, self.lead].astype(float)
        self._loaded = True

    def start(self):
        if not self._loaded:
            self._load()
        self._cursor = 0
        self._t_start = time.monotonic()

    def stop(self):
        self._t_start = None

    def read_chunk(self) -> np.ndarray:
        if self._t_start is None or self._signal is None:
            return np.array([])
        elapsed = (time.monotonic() - self._t_start) * self.speed
        target = int(elapsed * self.fs)
        target = min(target, len(self._signal))
        if target <= self._cursor:
            return np.array([])
        chunk = self._signal[self._cursor:target]
        self._cursor = target
        # Loop forever once we hit the end — useful for long demos.
        if self._cursor >= len(self._signal):
            self._cursor = 0
            self._t_start = time.monotonic()
        return chunk
