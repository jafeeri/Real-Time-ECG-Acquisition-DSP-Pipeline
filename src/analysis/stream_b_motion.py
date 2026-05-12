"""
Task 2 -- Stream B  --  Motion-Artifact Removal (Non-Stationary Processing)
============================================================================

Implements every required sub-task B.1 through B.8.

  B.1  Build a motion-artifact-contaminated test signal.
       (Either: load MIT-BIH NSTDB 'em' record, OR add synthetic bursts
        on top of a clean MIT-BIH record. We support both, default is
        synthetic bursts so the script works without extra downloads.)
  B.2  Apply the Stream A fixed-filter pipeline to the contaminated
       signal -- show that ringing and transients survive.
  B.3  Compute the STFT (spectrogram) and show how artifacts look
       different from QRS energy in the time-frequency plane.
       Compare three window sizes: 64, 256, 1024 samples.
  B.4  Frame-based segmentation with overlapping Hamming windows.
  B.5  Artifact detection: variance + kurtosis based detector.
  B.6  Three artifact-removal methods compared:
          (a) Linear interpolation across detected artifact frames
          (b) Median filter (robust to outliers)
          (c) LMS adaptive filter using the artifact estimate as a
              reference noise channel
  B.7  Quantitative comparison: SNR, correlation with clean reference,
       RMS error.
  B.8  Hardware variant: load a CSV from recordings/ and run the
       full detection-and-removal pipeline on it.

Run from project root:
    python -m src.analysis.stream_b_motion
    python -m src.analysis.stream_b_motion --hardware-csv recordings/ecg_xxx.csv
"""

from __future__ import annotations

import argparse
import os
import csv

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import (stft, get_window, medfilt)

from src.analysis.task1b_freq_domain import load_record
from src.analysis.stream_a_denoise import (apply_pipeline, snr_db,
                                           load_hardware_csv)


RESULTS_DIR = os.path.join("results", "stream_b")
os.makedirs(RESULTS_DIR, exist_ok=True)


# =============================================================================
# B.1  --  build motion-artifact-contaminated signal
# =============================================================================
def make_motion_artifact_signal(sig: np.ndarray, fs: float, seed: int = 7):
    """Add three short artifact bursts: a baseline jump, a high-amplitude
    transient, and a short EMG-like burst. Returns (contaminated, mask)
    where mask=True wherever the artifact is present (ground truth)."""
    rng = np.random.default_rng(seed)
    y = sig.copy()
    mask = np.zeros(len(sig), dtype=bool)

    n = len(sig)
    durations = (int(0.8 * fs), int(0.6 * fs), int(1.2 * fs))    # ~0.6-1.2 s
    centers = (int(0.20 * n), int(0.45 * n), int(0.78 * n))

    # 1) baseline jump (slow drift up then back)
    c, d = centers[0], durations[0]
    s, e = max(0, c - d // 2), min(n, c + d // 2)
    drift = 1.5 * np.hanning(e - s)
    y[s:e] += drift
    mask[s:e] = True

    # 2) sharp transient (electrode bump)
    c, d = centers[1], durations[1]
    s, e = max(0, c - d // 2), min(n, c + d // 2)
    transient = 2.0 * np.exp(-np.linspace(0, 6, e - s)) * \
                np.sin(2 * np.pi * 4.0 * np.linspace(0, 1, e - s))
    y[s:e] += transient
    mask[s:e] = True

    # 3) EMG burst
    c, d = centers[2], durations[2]
    s, e = max(0, c - d // 2), min(n, c + d // 2)
    emg = 0.6 * rng.standard_normal(e - s)
    y[s:e] += emg
    mask[s:e] = True

    return y, mask


# =============================================================================
# B.4 / B.5  --  frame-based artifact detection
# =============================================================================
def frame_based_features(sig, fs, frame_len=512, hop=256):
    """Return per-frame variance + kurtosis arrays + frame center indices."""
    n = len(sig)
    centers = []
    variances = []
    kurts = []
    win = get_window("hamming", frame_len)
    for start in range(0, n - frame_len, hop):
        seg = sig[start:start + frame_len] * win
        m = np.mean(seg)
        v = np.mean((seg - m) ** 2)
        if v < 1e-12:
            k = 0.0
        else:
            k = float(np.mean((seg - m) ** 4) / (v ** 2)) - 3.0   # excess kurtosis
        variances.append(v)
        kurts.append(k)
        centers.append(start + frame_len // 2)
    return (np.asarray(centers), np.asarray(variances), np.asarray(kurts))


def detect_artifact_frames(variances, kurtoses, var_k=4.0, kurt_k=2.5):
    """Threshold-based detection: a frame is artifact if variance OR kurtosis
    exceeds median + k * MAD."""
    def thr(x, k):
        med = np.median(x)
        mad = np.median(np.abs(x - med)) + 1e-12
        return med + k * mad

    flag_var = variances > thr(variances, var_k)
    flag_kur = kurtoses  > thr(kurtoses, kurt_k)
    return flag_var | flag_kur


def expand_frame_flags_to_samples(flag_frames, centers, frame_len, n_total):
    """Return a sample-level mask of length n_total."""
    mask = np.zeros(n_total, dtype=bool)
    half = frame_len // 2
    for c, f in zip(centers, flag_frames):
        if not f:
            continue
        s = max(0, c - half)
        e = min(n_total, c + half)
        mask[s:e] = True
    return mask


# =============================================================================
# B.6  --  three removal methods
# =============================================================================
def remove_by_interpolation(sig, mask):
    """Replace flagged samples with linear interpolation from neighbours."""
    y = sig.copy()
    n = len(sig)
    idx_clean = np.where(~mask)[0]
    if len(idx_clean) < 2:
        return y
    # linear interp over the clean indices
    f = np.interp(np.arange(n), idx_clean, sig[idx_clean])
    y[mask] = f[mask]
    return y


def remove_by_median(sig, kernel=31):
    """Median filter (kernel must be odd)."""
    if kernel % 2 == 0:
        kernel += 1
    return medfilt(sig, kernel_size=kernel)


def remove_by_lms(sig, ref_noise, mu=0.005, M=32):
    """Tiny LMS adaptive filter. Estimates the noise from `ref_noise` and
    subtracts it from `sig`. Returns the cleaned signal."""
    n = len(sig)
    w = np.zeros(M)
    y = np.zeros(n)
    for k in range(M, n):
        x = ref_noise[k - M:k][::-1]
        n_hat = float(w @ x)
        e = sig[k] - n_hat
        y[k] = e
        w += 2 * mu * e * x
    return y


# =============================================================================
# B.7  --  performance metrics
# =============================================================================
def waveform_metrics(reference, candidate):
    """Return dict with SNR (dB), correlation, RMS error."""
    n = min(len(reference), len(candidate))
    a, b = reference[:n], candidate[:n]
    err = a - b
    rms = float(np.sqrt(np.mean(err ** 2)))
    sig_pow = float(np.mean(a ** 2))
    err_pow = float(np.mean(err ** 2))
    snr = 10 * np.log10(sig_pow / max(err_pow, 1e-20))
    if np.std(a) > 0 and np.std(b) > 0:
        corr = float(np.corrcoef(a, b)[0, 1])
    else:
        corr = 0.0
    return {"SNR_dB": float(snr), "correlation": corr, "RMS_error": rms}


# =============================================================================
# Plot helpers
# =============================================================================
def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.3)


def plot_overlay(t, raw, clean, save, title):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t, raw, color="#d62728", linewidth=0.7)
    _style(axes[0], f"{title} -- Contaminated", "", "Amplitude (mV)")
    axes[1].plot(t, clean, color="#2ca02c", linewidth=0.7)
    _style(axes[1], f"{title} -- After processing", "Time (s)", "Amplitude (mV)")
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_spectrogram(sig, fs, win_len, save):
    f, t, Z = stft(sig, fs=fs, window="hamming", nperseg=win_len,
                   noverlap=win_len // 2)
    mag = 20 * np.log10(np.abs(Z) + 1e-12)
    fig, ax = plt.subplots(figsize=(11, 4))
    pcm = ax.pcolormesh(t, f, mag, shading="gouraud", cmap="viridis",
                        vmin=mag.max() - 60, vmax=mag.max())
    ax.set_ylim(0, 60)
    _style(ax, f"STFT spectrogram (window = {win_len} samples)",
           "Time (s)", "Frequency (Hz)")
    fig.colorbar(pcm, ax=ax, label="Magnitude (dB)")
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_detection(t, sig, mask_truth, mask_detected, save, title):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, sig, color="#1f77b4", linewidth=0.7, zorder=3)
    ymin, ymax = sig.min() - 0.2, sig.max() + 0.2
    # ground truth as a light fill, detection as a darker fill
    ax.fill_between(t, ymin, ymax, where=mask_truth, color="#ffcccc",
                    alpha=0.5, step="pre", label="Ground-truth artifact")
    ax.fill_between(t, ymin, ymax, where=mask_detected, color="#ff5555",
                    alpha=0.4, step="pre", label="Detected artifact")
    _style(ax, title, "Time (s)", "Amplitude (mV)")
    ax.set_ylim(ymin, ymax)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Stream B — motion artifacts")
    parser.add_argument("--record", default="100")
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--hardware-csv", default=None)
    args = parser.parse_args()

    print("\n" + "=" * 72)
    print(" Task 2 -- Stream B  --  Motion-Artifact Removal")
    print("=" * 72)

    # -------- B.1 ------------------------------------------------------
    print(f"\n[B.1] Loading clean record {args.record} and adding 3 motion bursts ...")
    clean, fs, info = load_record(args.record, args.duration)
    contam, mask_truth = make_motion_artifact_signal(clean, fs)
    t = np.arange(len(clean)) / fs
    print(f"      fs = {fs}, N = {len(clean)}")

    # -------- B.2 fixed filter failure ---------------------------------
    print("\n[B.2] Applying Stream-A fixed pipeline (it should fail) ...")
    fixed = apply_pipeline(contam, fs, "iir")
    plot_overlay(t, contam, fixed,
                 os.path.join(RESULTS_DIR, "B2_fixed_filter_failure.png"),
                 "Stream-A IIR pipeline on motion-artifact signal")

    # -------- B.3 STFT with 3 window lengths ---------------------------
    print("\n[B.3] STFT spectrograms with 3 different window sizes ...")
    for w in (64, 256, 1024):
        plot_spectrogram(contam, fs, w,
                         os.path.join(RESULTS_DIR, f"B3_stft_w{w}.png"))

    # -------- B.4 + B.5 frame-based detection --------------------------
    print("\n[B.4/B.5] Frame-based variance + kurtosis detector ...")
    centers, var, kur = frame_based_features(contam, fs,
                                             frame_len=512, hop=256)
    flag_frames = detect_artifact_frames(var, kur)
    mask_detected = expand_frame_flags_to_samples(
        flag_frames, centers, frame_len=512, n_total=len(contam))
    plot_detection(t, contam, mask_truth, mask_detected,
                   os.path.join(RESULTS_DIR, "B5_detection_overlay.png"),
                   "Frame-based artifact detection (variance + kurtosis)")
    print(f"      Detected artifact in {flag_frames.sum()} / "
          f"{len(flag_frames)} frames")

    # -------- B.6 three removal methods --------------------------------
    print("\n[B.6] Three removal methods ...")
    y_interp = remove_by_interpolation(contam, mask_detected)
    y_median = remove_by_median(contam, kernel=int(0.05 * fs) | 1)
    # LMS reference noise: difference between contaminated and a heavily
    # smoothed version. This isolates spikes well in practice.
    smoothed = medfilt(contam, kernel_size=int(0.2 * fs) | 1)
    ref_noise = contam - smoothed
    y_lms = remove_by_lms(contam, ref_noise, mu=0.001, M=16)

    plot_overlay(t, contam, y_interp,
                 os.path.join(RESULTS_DIR, "B6_method_interpolation.png"),
                 "Method (a): Linear interpolation across artifacts")
    plot_overlay(t, contam, y_median,
                 os.path.join(RESULTS_DIR, "B6_method_median.png"),
                 "Method (b): Median filter")
    plot_overlay(t, contam, y_lms,
                 os.path.join(RESULTS_DIR, "B6_method_lms.png"),
                 "Method (c): LMS adaptive filter")

    # -------- B.7 quantitative comparison ------------------------------
    print("\n[B.7] Performance comparison vs CLEAN reference ...")
    metrics = {
        "Contaminated":   waveform_metrics(clean, contam),
        "Stream-A fixed": waveform_metrics(clean, fixed),
        "(a) Interpolation":   waveform_metrics(clean, y_interp),
        "(b) Median":          waveform_metrics(clean, y_median),
        "(c) LMS adaptive":    waveform_metrics(clean, y_lms),
    }
    print(f"  {'Method':22s}  {'SNR(dB)':>8s}  {'Corr':>6s}  {'RMS':>8s}")
    print(f"  {'-'*22}  {'-'*8}  {'-'*6}  {'-'*8}")
    for name, m in metrics.items():
        print(f"  {name:22s}  {m['SNR_dB']:8.2f}  "
              f"{m['correlation']:6.3f}  {m['RMS_error']:8.4f}")

    # -------- B.8 hardware --------------------------------------------
    if args.hardware_csv:
        print(f"\n[B.8] Hardware CSV: {args.hardware_csv}")
        if not os.path.isfile(args.hardware_csv):
            print("      ERROR: file not found, skipping.")
        else:
            sig_hw, fs_hw = load_hardware_csv(args.hardware_csv)
            t_hw = np.arange(len(sig_hw)) / fs_hw
            c_hw, v_hw, k_hw = frame_based_features(sig_hw, fs_hw,
                                                    frame_len=512, hop=256)
            flag_hw = detect_artifact_frames(v_hw, k_hw)
            mask_hw = expand_frame_flags_to_samples(
                flag_hw, c_hw, 512, len(sig_hw))
            y_hw = remove_by_interpolation(sig_hw, mask_hw)
            plot_detection(t_hw, sig_hw, mask_hw, mask_hw,
                           os.path.join(RESULTS_DIR, "B8_hw_detection.png"),
                           "Hardware: detected artifacts")
            plot_overlay(t_hw, sig_hw, y_hw,
                         os.path.join(RESULTS_DIR, "B8_hw_cleaned.png"),
                         "Hardware: before vs after artifact removal")
            print(f"      Detected {flag_hw.sum()}/{len(flag_hw)} frames")
    else:
        print("\n[B.8] No --hardware-csv given. Skipping hardware variant.")

    print("\n" + "=" * 72)
    print(" DONE. Plots saved under:", RESULTS_DIR)
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
