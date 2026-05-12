"""Noise injection — used by the GUI's 'Add Noise' switches.

This is a teaching feature: students can inject realistic ECG noise on top of a
clean signal and watch the filter pipeline strip it back out. Lecturers like to
see this kind of demonstration.
"""

import numpy as np


class NoiseConfig:
    def __init__(self):
        self.powerline = False     # 50 Hz sinusoid
        self.baseline = False      # slow drift
        self.emg = False           # high-frequency white noise (muscle artifact)
        self.motion = False        # low-frequency burst (electrode motion)

        self.powerline_amp = 0.15
        self.baseline_amp = 0.30
        self.emg_amp = 0.05
        self.motion_amp = 0.25
        self.motion_period_s = 4.0


def inject(signal: np.ndarray, fs: float, t0: float, cfg: NoiseConfig) -> np.ndarray:
    """Add the configured noises to `signal`. `t0` is the time of signal[0] in s."""
    n = len(signal)
    if n == 0:
        return signal
    out = signal.astype(float, copy=True)
    t = t0 + np.arange(n) / fs
    amp_signal = float(np.std(signal)) if np.std(signal) > 0 else 1.0

    if cfg.powerline:
        out += cfg.powerline_amp * amp_signal * np.sin(2 * np.pi * 50.0 * t)
    if cfg.baseline:
        out += cfg.baseline_amp * amp_signal * np.sin(2 * np.pi * 0.3 * t)
    if cfg.emg:
        out += cfg.emg_amp * amp_signal * np.random.randn(n)
    if cfg.motion:
        # slow square-ish bursts
        out += cfg.motion_amp * amp_signal * np.sign(np.sin(2 * np.pi * t / cfg.motion_period_s)) \
               * (np.abs(np.sin(2 * np.pi * t / cfg.motion_period_s)) ** 4)
    return out
