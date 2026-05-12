"""Central configuration for the ECG dashboard."""

# ----- Sampling -----
DEFAULT_FS = 360            # Hz; matches MIT-BIH record 100. Auto-overridden by source.
ESP32_FS_HZ = 250           # Hz; what the ESP32 firmware streams at.

# ----- Display -----
DISPLAY_WINDOW_SEC = 10     # rolling window length on screen
GUI_REFRESH_HZ = 30         # how often the dashboard redraws

# ----- Filters (Hz) -----
NOTCH_FREQ = 50.0           # powerline (Pakistan / Europe). Use 60.0 in US.
NOTCH_Q = 30.0              # quality factor for IIR notch
DISPLAY_BAND = (0.5, 40.0)  # band the user sees on the "Filtered" panel
QRS_BAND = (5.0, 15.0)      # band fed to Pan-Tompkins R-peak detector

# ----- R-peak / metrics -----
REFRACTORY_HARD_MS = 200    # absolute physiological refractory
REFRACTORY_SOFT_MS = 360    # T-wave discrimination zone
BPM_WINDOW_SEC = 10         # heart rate is averaged every 10 s (per spec)
HRV_WINDOW_SEC = 60         # HRV after one full minute (per spec)

# ----- Theme -----
BG = "#1f2024"
PANEL = "#2a2c33"
GRID = "#3a3c44"
TEXT = "#e8e8ec"
MUTED = "#9aa0a6"
ACCENT_R = "#ef5350"   # R peak
ACCENT_P = "#42a5f5"   # P wave
ACCENT_T = "#26c6a8"   # T wave
ACCENT_Q = "#ffb74d"   # Q
ACCENT_S = "#ffb74d"   # S
ACCENT_HR = "#ef5350"
ACCENT_SDNN = "#26c6a8"
ACCENT_RMSSD = "#9575cd"
ACCENT_RAW = "#42a5f5"
ACCENT_FILT = "#26c6a8"
