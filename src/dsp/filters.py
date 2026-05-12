"""ECG filter pipeline.

We expose two filtered views of the signal:
  * `display_filter`  -> 0.5–40 Hz bandpass + 50 Hz notch. This is what the user sees.
  * `qrs_filter`      -> 5–15 Hz bandpass. Fed to Pan-Tompkins for R-peak detection.

Both use zero-phase filtering (filtfilt) so peaks are not time-shifted.
"""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch

from src import config


def _butter_band(low, high, fs, order=4):
    nyq = 0.5 * fs
    return butter(order, [low / nyq, high / nyq], btype="band")


def _butter_high(cutoff, fs, order=4):
    nyq = 0.5 * fs
    return butter(order, cutoff / nyq, btype="high")


class ECGFilter:
    """Stateless filter helper. Designs filters once for a given Fs."""

    def __init__(self, fs: float):
        self.fs = fs
        # Display band 0.5–40 Hz
        self.b_disp, self.a_disp = _butter_band(*config.DISPLAY_BAND, fs)
        # QRS band 5–15 Hz (Pan-Tompkins front end)
        self.b_qrs, self.a_qrs = _butter_band(*config.QRS_BAND, fs)
        # Powerline notch (50 Hz by default)
        self.b_notch, self.a_notch = iirnotch(config.NOTCH_FREQ / (fs / 2), config.NOTCH_Q)
        # Baseline-wander high-pass (0.5 Hz)
        self.b_base, self.a_base = _butter_high(0.5, fs)

    @staticmethod
    def _safe_filtfilt(b, a, x):
        # filtfilt requires len(x) > 3*max(len(a),len(b)). Pad short windows.
        pad = 3 * max(len(a), len(b))
        if len(x) <= pad:
            return x.astype(float, copy=False)
        return filtfilt(b, a, x)

    def remove_baseline(self, x):
        return self._safe_filtfilt(self.b_base, self.a_base, x)

    def notch_50hz(self, x):
        return self._safe_filtfilt(self.b_notch, self.a_notch, x)

    def display_filter(self, x):
        """0.5–40 Hz band + 50 Hz notch — the 'clean ECG' shown to the user."""
        x = np.asarray(x, dtype=float)
        x = x - np.mean(x)                       # remove DC
        x = self.notch_50hz(x)                   # kill powerline
        x = self._safe_filtfilt(self.b_disp, self.a_disp, x)
        return x

    def qrs_filter(self, x):
        """5–15 Hz band — input to Pan-Tompkins."""
        x = np.asarray(x, dtype=float)
        x = x - np.mean(x)
        return self._safe_filtfilt(self.b_qrs, self.a_qrs, x)
