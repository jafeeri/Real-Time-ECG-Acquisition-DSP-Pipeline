"""
Task 2 -- Stream A  --  Classical Denoising
============================================

Implements every required sub-task A.1 through A.9 in order.

  A.1  Load + time-domain inspection
  A.2  FFT magnitude spectrum with annotated noise peaks
  A.3  SNR before filtering (signal vs each noise band)
  A.4  High-pass filter (FIR vs IIR) for baseline-wander removal
  A.5  Notch filter at 50 Hz for powerline interference
  A.6  Low-pass filter (FIR vs IIR) for EMG noise (cutoff 40 Hz)
  A.7  Combined HP -> Notch -> LP pipeline + before/after time + freq plots
  A.8  Group-delay analysis of every filter
  A.9  Same pipeline applied to a hardware CSV (recordings/*.csv)

Run from project root:
    python -m src.analysis.stream_a_denoise --record 100 --duration 30
    python -m src.analysis.stream_a_denoise --record 100 --hardware-csv recordings/ecg_xxx.csv
"""

from __future__ import annotations

import argparse
import os
import csv

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import (butter, firwin, iirnotch, filtfilt, lfilter,
                          freqz, group_delay, welch)

from src.analysis.task1b_freq_domain import load_record, fft_single_sided


RESULTS_DIR = os.path.join("results", "stream_a")
os.makedirs(RESULTS_DIR, exist_ok=True)


# =============================================================================
# A.4 / A.5 / A.6  --  filter design helpers
# =============================================================================
def design_hp_iir(fs, cutoff=0.5, order=4):
    """4th-order Butterworth high-pass for baseline wander removal."""
    return butter(order, cutoff / (fs / 2), btype="high")


def design_hp_fir(fs, cutoff=0.5, numtaps=1001):
    """Linear-phase FIR high-pass (Hamming-windowed)."""
    if numtaps % 2 == 0:
        numtaps += 1
    return firwin(numtaps, cutoff, fs=fs, pass_zero=False, window="hamming"), 1.0


def design_notch_iir(fs, freq=50.0, q=30.0):
    """IIR notch filter at 50 Hz (Q = 30)."""
    return iirnotch(freq / (fs / 2), q)


def design_lp_iir(fs, cutoff=40.0, order=4):
    """4th-order Butterworth low-pass for EMG noise removal."""
    return butter(order, cutoff / (fs / 2), btype="low")


def design_lp_fir(fs, cutoff=40.0, numtaps=101):
    """Linear-phase FIR low-pass (Hamming-windowed)."""
    if numtaps % 2 == 0:
        numtaps += 1
    return firwin(numtaps, cutoff, fs=fs, window="hamming"), 1.0


# =============================================================================
# A.3  --  SNR estimation
# =============================================================================
_np_trap = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)

def band_power(f, p, lo, hi):
    """Integrate Welch PSD over [lo, hi] Hz. Uses np.trapezoid (NumPy 2.0+)
    or np.trapz (NumPy < 2.0) -- whichever is available."""
    mask = (f >= lo) & (f <= hi)
    if not np.any(mask):
        return 0.0
    return float(_np_trap(p[mask], f[mask]))


def snr_db(sig: np.ndarray, fs: float) -> dict:
    """Estimate signal vs noise band powers and overall SNR in dB."""
    f, p = welch(sig, fs=fs, nperseg=min(len(sig), int(8 * fs)))

    p_signal   = band_power(f, p,  0.5, 40.0)        # ECG band
    p_baseline = band_power(f, p,  0.0,  0.5)        # baseline wander
    p_pl       = band_power(f, p, 49.0, 51.0)        # powerline
    p_emg      = band_power(f, p, 100.0, fs / 2)     # EMG / muscle
    p_noise    = p_baseline + p_pl + p_emg

    snr = 10 * np.log10(p_signal / max(p_noise, 1e-20))
    return {
        "signal_power":   p_signal,
        "baseline_power": p_baseline,
        "powerline_power": p_pl,
        "emg_power":      p_emg,
        "noise_power":    p_noise,
        "SNR_dB":         float(snr),
    }


# =============================================================================
# Plot helpers
# =============================================================================
def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.3)


def plot_filter_response(b, a, fs, name, save):
    """Magnitude + phase response of a single filter."""
    w, h = freqz(b, a, worN=8192, fs=fs)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    ax1.plot(w, mag_db, color="#1f77b4")
    _style(ax1, f"{name} -- Magnitude response", "", "Magnitude (dB)")
    ax1.axhline(-3, color="grey", linestyle="--", linewidth=0.7,
                label="-3 dB")
    ax1.legend(loc="best", fontsize=8)
    ax1.set_ylim(-80, 5)

    phase = np.unwrap(np.angle(h))
    ax2.plot(w, phase, color="#d62728")
    _style(ax2, f"{name} -- Phase response", "Frequency (Hz)", "Phase (rad)")
    ax2.set_xlim(0, fs / 2)

    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_group_delay(b, a, fs, name, save):
    w, gd = group_delay((b, a), w=8192, fs=fs)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(w, gd / fs * 1000.0, color="#9467bd")
    _style(ax, f"{name} -- Group delay",
           "Frequency (Hz)", "Group delay (ms)")
    ax.set_xlim(0, fs / 2)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_before_after_time(t, raw, clean, fs, save, title="Before vs After"):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t, raw, color="#1f77b4", linewidth=0.7)
    _style(axes[0], f"{title} -- Raw", "", "Amplitude (mV)")
    axes[1].plot(t, clean, color="#2ca02c", linewidth=0.7)
    _style(axes[1], f"{title} -- Cleaned", "Time (s)", "Amplitude (mV)")
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_before_after_freq(raw, clean, fs, save, title="Before vs After"):
    f_r, m_r = fft_single_sided(raw, fs)
    f_c, m_c = fft_single_sided(clean, fs)
    fig, ax = plt.subplots(figsize=(12, 4))
    mask_r = f_r <= 60
    mask_c = f_c <= 60
    ax.plot(f_r[mask_r], 20 * np.log10(m_r[mask_r] + 1e-12),
            color="#1f77b4", label="Raw", linewidth=0.9)
    ax.plot(f_c[mask_c], 20 * np.log10(m_c[mask_c] + 1e-12),
            color="#2ca02c", label="Cleaned", linewidth=0.9)
    _style(ax, f"{title} -- Spectrum (dB)", "Frequency (Hz)", "Magnitude (dB)")
    ax.set_xlim(0, 60)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_annotated_raw_spectrum(sig, fs, save, title):
    f, mag = fft_single_sided(sig, fs)
    fig, ax = plt.subplots(figsize=(12, 5))
    mask = f <= 60
    ax.plot(f[mask], mag[mask], color="#222", linewidth=0.9, zorder=4)

    bands = [
        (0.0, 0.5, "#ff9999", "Baseline wander (<0.5 Hz)"),
        (0.5, 40.0, "#a1d99b", "ECG band (0.5-40 Hz)"),
        (49.0, 51.0, "#ff7f0e", "Powerline 50 Hz"),
        (100.0, fs / 2, "#bbbbbb", "EMG (>100 Hz)"),
    ]
    for lo, hi, color, lbl in bands:
        if lo < 60:
            ax.axvspan(lo, min(hi, 60), alpha=0.25, color=color,
                       label=lbl, zorder=1)
    _style(ax, title, "Frequency (Hz)", "Magnitude (mV)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(0, 60)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


# =============================================================================
# A.7  --  combined pipeline
# =============================================================================
def apply_pipeline(sig, fs, mode="iir"):
    """Apply HP -> Notch -> LP. mode in {iir, fir}."""
    if mode == "iir":
        b_hp, a_hp = design_hp_iir(fs)
        b_lp, a_lp = design_lp_iir(fs)
    else:
        b_hp, a_hp = design_hp_fir(fs)
        b_lp, a_lp = design_lp_fir(fs)
    b_n,  a_n  = design_notch_iir(fs)

    # Use filtfilt so that we can compare apples to apples across FIR/IIR
    # without phase artifacts contaminating SNR numbers
    y = filtfilt(b_hp, a_hp, sig)
    y = filtfilt(b_n, a_n, y)
    y = filtfilt(b_lp, a_lp, y)
    return y


# =============================================================================
# Hardware CSV loader  (A.9)
# =============================================================================
def load_hardware_csv(path: str):
    """Read recordings/*.csv from the dashboard. Returns (signal, fs)."""
    t = []
    v = []
    with open(path, "r") as f:
        r = csv.reader(f)
        next(r)                # header
        for row in r:
            if len(row) < 2:
                continue
            try:
                t.append(float(row[0]))
                v.append(float(row[1]))
            except ValueError:
                continue
    t = np.array(t)
    v = np.array(v)
    if len(t) < 2:
        raise ValueError(f"CSV {path} has no usable samples")
    dt = np.median(np.diff(t))
    fs = 1.0 / dt
    return v, float(fs)


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Stream A — denoising")
    parser.add_argument("--record", default="100")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--hardware-csv", default=None,
                        help="Optional CSV from recordings/ folder for A.9")
    args = parser.parse_args()

    print("\n" + "=" * 72)
    print(" Task 2 -- Stream A  --  Classical Denoising")
    print("=" * 72)

    # -------- A.1 Load --------------------------------------------------
    print(f"\n[A.1] Loading record {args.record} ...")
    sig, fs, info = load_record(args.record, args.duration)
    t = np.arange(len(sig)) / fs
    print(f"      fs = {fs} Hz, duration = {info.duration_s:.1f} s, "
          f"N = {info.n_samples}")

    # Inject realistic noise on top of the clean MIT-BIH record so we can
    # *prove* the filters do something. Real ESP32 data is already noisy.
    rng = np.random.default_rng(42)
    baseline = 0.20 * np.sin(2 * np.pi * 0.20 * t)         # 0.2 Hz wander
    powerline = 0.10 * np.sin(2 * np.pi * 50.0 * t)        # 50 Hz hum
    emg = 0.05 * rng.standard_normal(len(t))               # broadband
    sig_noisy = sig + baseline + powerline + emg
    print("      injected: 0.20 Hz baseline wander, 50 Hz powerline, EMG noise")

    # -------- A.2 Annotated raw spectrum --------------------------------
    print("\n[A.2] FFT + annotated noise peaks ...")
    plot_annotated_raw_spectrum(
        sig_noisy, fs,
        os.path.join(RESULTS_DIR, "A2_raw_spectrum_annotated.png"),
        f"Raw noisy ECG spectrum -- record {args.record}")

    # -------- A.3 SNR before --------------------------------------------
    print("\n[A.3] SNR computation before filtering ...")
    snr_before = snr_db(sig_noisy, fs)
    for k, v in snr_before.items():
        print(f"      {k:18s} = {v:.6f}")

    # -------- A.4 HP filter responses -----------------------------------
    print("\n[A.4] High-pass filter (FIR vs IIR) for baseline wander ...")
    b_hp_iir, a_hp_iir = design_hp_iir(fs)
    b_hp_fir, a_hp_fir = design_hp_fir(fs)
    plot_filter_response(b_hp_iir, a_hp_iir, fs,
                         "High-pass IIR Butterworth (4th order, fc=0.5 Hz)",
                         os.path.join(RESULTS_DIR, "A4_hp_iir_response.png"))
    plot_filter_response(b_hp_fir, a_hp_fir, fs,
                         "High-pass FIR (Hamming, 1001 taps, fc=0.5 Hz)",
                         os.path.join(RESULTS_DIR, "A4_hp_fir_response.png"))

    # -------- A.5 Notch filter ------------------------------------------
    print("\n[A.5] Notch filter @ 50 Hz ...")
    b_n, a_n = design_notch_iir(fs)
    plot_filter_response(b_n, a_n, fs,
                         "Notch IIR (50 Hz, Q=30)",
                         os.path.join(RESULTS_DIR, "A5_notch_response.png"))

    # -------- A.6 LP filter responses -----------------------------------
    print("\n[A.6] Low-pass filter (FIR vs IIR) for EMG noise ...")
    b_lp_iir, a_lp_iir = design_lp_iir(fs)
    b_lp_fir, a_lp_fir = design_lp_fir(fs)
    plot_filter_response(b_lp_iir, a_lp_iir, fs,
                         "Low-pass IIR Butterworth (4th order, fc=40 Hz)",
                         os.path.join(RESULTS_DIR, "A6_lp_iir_response.png"))
    plot_filter_response(b_lp_fir, a_lp_fir, fs,
                         "Low-pass FIR (Hamming, 101 taps, fc=40 Hz)",
                         os.path.join(RESULTS_DIR, "A6_lp_fir_response.png"))

    # -------- A.7 Combined pipeline -------------------------------------
    print("\n[A.7] Combined pipeline HP -> Notch -> LP ...")
    cleaned_iir = apply_pipeline(sig_noisy, fs, "iir")
    cleaned_fir = apply_pipeline(sig_noisy, fs, "fir")

    plot_before_after_time(
        t, sig_noisy, cleaned_iir, fs,
        os.path.join(RESULTS_DIR, "A7_time_iir.png"),
        title="IIR pipeline")
    plot_before_after_time(
        t, sig_noisy, cleaned_fir, fs,
        os.path.join(RESULTS_DIR, "A7_time_fir.png"),
        title="FIR pipeline")
    plot_before_after_freq(
        sig_noisy, cleaned_iir, fs,
        os.path.join(RESULTS_DIR, "A7_freq_iir.png"),
        title="IIR pipeline")
    plot_before_after_freq(
        sig_noisy, cleaned_fir, fs,
        os.path.join(RESULTS_DIR, "A7_freq_fir.png"),
        title="FIR pipeline")

    snr_after_iir = snr_db(cleaned_iir, fs)
    snr_after_fir = snr_db(cleaned_fir, fs)
    print(f"      SNR (raw)         = {snr_before['SNR_dB']:6.2f} dB")
    print(f"      SNR (after IIR)   = {snr_after_iir['SNR_dB']:6.2f} dB"
          f"  (improvement {snr_after_iir['SNR_dB'] - snr_before['SNR_dB']:+.2f} dB)")
    print(f"      SNR (after FIR)   = {snr_after_fir['SNR_dB']:6.2f} dB"
          f"  (improvement {snr_after_fir['SNR_dB'] - snr_before['SNR_dB']:+.2f} dB)")

    # -------- A.8 Group delay -------------------------------------------
    print("\n[A.8] Group-delay plots ...")
    plot_group_delay(b_hp_iir, a_hp_iir, fs, "HP IIR Butterworth",
                     os.path.join(RESULTS_DIR, "A8_gd_hp_iir.png"))
    plot_group_delay(b_hp_fir, a_hp_fir, fs, "HP FIR (linear phase)",
                     os.path.join(RESULTS_DIR, "A8_gd_hp_fir.png"))
    plot_group_delay(b_n, a_n, fs, "Notch IIR",
                     os.path.join(RESULTS_DIR, "A8_gd_notch.png"))
    plot_group_delay(b_lp_iir, a_lp_iir, fs, "LP IIR Butterworth",
                     os.path.join(RESULTS_DIR, "A8_gd_lp_iir.png"))
    plot_group_delay(b_lp_fir, a_lp_fir, fs, "LP FIR (linear phase)",
                     os.path.join(RESULTS_DIR, "A8_gd_lp_fir.png"))

    # -------- A.9 Hardware ----------------------------------------------
    if args.hardware_csv:
        print(f"\n[A.9] Hardware CSV: {args.hardware_csv}")
        if not os.path.isfile(args.hardware_csv):
            print(f"      ERROR: file not found, skipping.")
        else:
            sig_hw, fs_hw = load_hardware_csv(args.hardware_csv)
            t_hw = np.arange(len(sig_hw)) / fs_hw
            print(f"      Loaded {len(sig_hw)} samples at fs={fs_hw:.1f} Hz")
            cleaned_hw = apply_pipeline(sig_hw, fs_hw, "iir")
            plot_before_after_time(
                t_hw, sig_hw, cleaned_hw, fs_hw,
                os.path.join(RESULTS_DIR, "A9_hardware_time.png"),
                title=f"Hardware ECG ({os.path.basename(args.hardware_csv)})")
            plot_before_after_freq(
                sig_hw, cleaned_hw, fs_hw,
                os.path.join(RESULTS_DIR, "A9_hardware_freq.png"),
                title="Hardware ECG")
            snr_hw_before = snr_db(sig_hw, fs_hw)
            snr_hw_after = snr_db(cleaned_hw, fs_hw)
            print(f"      Hardware SNR before = {snr_hw_before['SNR_dB']:6.2f} dB")
            print(f"      Hardware SNR after  = {snr_hw_after['SNR_dB']:6.2f} dB")
    else:
        print("\n[A.9] No --hardware-csv given. Skipping (use a CSV from recordings/).")

    # -------- Summary ---------------------------------------------------
    print("\n" + "=" * 72)
    print(" SNR summary table for the report")
    print("=" * 72)
    print(f"  {'Stage':30s}  {'SNR (dB)':>10s}")
    print(f"  {'-'*30}  {'-'*10}")
    print(f"  {'Raw noisy':30s}  {snr_before['SNR_dB']:10.2f}")
    print(f"  {'After HP -> Notch -> LP (IIR)':30s}  {snr_after_iir['SNR_dB']:10.2f}")
    print(f"  {'After HP -> Notch -> LP (FIR)':30s}  {snr_after_fir['SNR_dB']:10.2f}")
    print("\n DONE. All plots saved under:", RESULTS_DIR)
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
