"""Abstract data source. The dashboard pulls samples through this interface."""

from __future__ import annotations
import numpy as np


class ECGSource:
    """A streaming ECG source.

    Conceptually it produces samples at `fs` Hz. The dashboard polls
    `read_chunk()` on a Qt timer; whatever samples have arrived since the last
    call are returned. Subclasses must implement `start`, `stop`, and `read_chunk`.
    """

    fs: float = 360.0           # sampling rate in Hz; subclasses must set this
    name: str = "base"

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def read_chunk(self) -> np.ndarray:
        """Return any new samples since the last call (may be empty)."""
        raise NotImplementedError
