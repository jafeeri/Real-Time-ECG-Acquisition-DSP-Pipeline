"""ESP32 / Arduino serial reader.

Expected line protocol from the firmware: one ASCII integer per line, e.g.
    1842\n
    1855\n
    ...
sent at ~250 Hz. The 12-bit ESP32-S3 ADC returns 0..4095. We center at 2048
and rescale to volts so the rest of the pipeline sees a familiar amplitude.

Runs the serial read loop on a background thread and exposes a non-blocking
`read_chunk()` to the GUI's Qt timer.
"""

from __future__ import annotations
import threading
from collections import deque

import numpy as np

try:
    import serial
except ImportError:                                                # pragma: no cover
    serial = None

from src.sources.base import ECGSource
from src import config


class SerialSource(ECGSource):
    name = "serial"

    def __init__(self, port: str, baud: int = 115200, fs: float = config.ESP32_FS_HZ,
                 adc_max: int = 4095, vref: float = 3.3):
        if serial is None:
            raise RuntimeError("pyserial is not installed — `pip install pyserial`")
        self.fs = fs
        self.port = port
        self.baud = baud
        self.adc_max = adc_max
        self.vref = vref
        self._ser = None
        self._buf: deque[float] = deque()
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def _scale(self, raw: int) -> float:
        # Center at mid-rail then convert to volts. AD8232 sits around mid-rail at rest.
        return (raw - self.adc_max / 2.0) / (self.adc_max / 2.0) * (self.vref / 2.0)

    def _reader_loop(self):
        assert self._ser is not None
        while not self._stop_evt.is_set():
            try:
                line = self._ser.readline()
                if not line:
                    continue
                txt = line.decode("ascii", errors="ignore").strip()
                if not txt or not (txt.lstrip("-").isdigit()):
                    continue
                val = self._scale(int(txt))
                with self._lock:
                    self._buf.append(val)
            except Exception:
                # Don't kill the thread on a bad read — just keep going.
                continue

    def start(self):
        self._ser = serial.Serial(self.port, self.baud, timeout=0.05)
        self._ser.reset_input_buffer()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._ser:
            try:
                self._ser.close()
            finally:
                self._ser = None

    def read_chunk(self) -> np.ndarray:
        with self._lock:
            if not self._buf:
                return np.array([])
            arr = np.fromiter(self._buf, dtype=float)
            self._buf.clear()
        return arr


def list_ports() -> list[str]:
    """Return COM ports the OS reports — used to populate the GUI dropdown."""
    try:
        from serial.tools import list_ports as _lp
        return [p.device for p in _lp.comports()]
    except Exception:
        return []
