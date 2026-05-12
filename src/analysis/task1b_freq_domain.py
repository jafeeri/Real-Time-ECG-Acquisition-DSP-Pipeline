"""
Task 1B  --  Frequency-Domain Analysis of an ECG Signal
========================================================

Pipeline implemented (in this exact order):

  Step 1   Load record from MIT-BIH (record 100 by default) via wfdb.
  Step 2   Compute single-sided FFT magnitude spectrum  |X(f)| / N.
  Step 3   Compute Welch PSD as a smoother estimate of the spectrum.
  Step 4   Plot:
              (a) full spectrum 0 .. Fs/2
              (b) zoomed-in 0 .. 50 Hz
              (c) zoomed + annotated bands (baseline, P/T, QRS, powerline)
  Step 5   Heart-rate verification:
              (a) Time-domain HR from RR intervals (Pan-Tompkins)
              (b) Frequency-domain HR from the dominant peak in the
                  HR band (0.7 .. 3 Hz, i.e. 42 .. 180 BPM)
              Report % error between the two.
  Step 6   Print all numbers + dataset metadata, and save every plot
           as a PNG into  results/task1b/

Run from project root:
    python -m src.analysis.task1b_freq_domain
or with a different record:
    python -m src.analysis.task1b_freq_domain --record 101 --duration 60
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

from src.dsp.filters import ECGFilter
from src.dsp.pan_tompkins import detect_r_peaks
from src.dsp.hrv import bpm_from_rr, rr_intervals_ms, sdnn_ms, rmssd_ms, pnn50_pct


# -----------------------------------------------------------------------------
RESULTS_DIR = os.path.join("results", "task1b")
os.makedirs(RESULTS_DIR, exist_ok=True)


@dataclass
class DatasetInfo:
    source: str
    record: str
    fs_hz: float
    duration_s: float
    n_samples: int
    lead_name: str
    classification: str         # "Normal sinus rhythm", "PVC", etc.
    age: str
    gender: str
    url: str


# ---------- LOADER ----------------------------------------------------------
def load_record(record: str = "100", duration_s: float = 60.0,
                lead: int = 0, data_dir: str = "data/mitdb"):
    """Load a record from MIT-BIH and return (signal, fs, info)."""
    import wfdb
    os.makedirs(data_dir, exist_ok=True)
    local = os.path.join(data_dir, record)
    if os.path.isfile(local + ".dat") and os.path.isfile(local + ".hea"):
        rec = wfdb.rdrecord(local)
    else:
        rec = wfdb.rdrecord(record, pn_dir="mitdb")
        wfdb.wrsamp(record, fs=int(rec.fs), units=rec.units,
                    sig_name=rec.sig_name, p_signal=rec.p_signal,
                    fmt=["16"] * rec.n_sig, write_dir=data_dir)

    fs = float(rec.fs)
    n = min(int(duration_s * fs), rec.p_signal.shape[0])
    sig = rec.p_signal[:n, lead].astype(float)

    # MIT-BIH record-100 metadata is well-documented:
    # https://physionet.org/content/mitdb/1.0.0/100.hea
    # Subject info isn't published per record; we cite what is public.
    classification_table = {
        "100": "Normal sinus rhythm with rare ectopic beats",
        "101": "Normal sinus rhythm",
        "102": "Paced rhythm",
        "103": "Normal sinus rhythm",
        "104": "Paced rhythm",
        "105": "Normal sinus rhythm",
        "106": "Frequent PVCs (premature ventricular contractions)",
        "107": "Paced rhythm",
        "108": "Normal sinus rhythm with bigeminy",
        "109": "Normal sinus rhythm with LBBB",
    }
    info = DatasetInfo(
        source="MIT-BIH Arrhythmia Database (PhysioNet)",
        record=record,
        fs_hz=fs,
        duration_s=n / fs,
        n_samples=n,
        lead_name=rec.sig_name[lead],
        classification=classification_table.get(record, "See record header"),
        age="Adult (per MIT-BIH dataset, individual ages not published)",
        gender="See PhysioNet documentation",
        url=f"https://physionet.org/content/mitdb/1.0.0/{record}/",
    )
    return sig, fs, info


# ---------- SPECTRA ---------------------------------------------------------
def fft_single_sided(x: np.ndarray, fs: float):
    """Return (frequencies_hz, |X(f)|/N normalised single-sided magnitude)."""
    N = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(N, d=1.0 / fs)
    mag = np.abs(X) / N
    # single-sided correction (skip DC and Nyquist)
    if N > 1:
        mag[1:-1] *= 2
    return f, mag


def welch_psd(x: np.ndarray, fs: float, nperseg: int | None = None):
    if nperseg is None:
        nperseg = min(len(x), int(8 * fs))   # 8-second segments
    f, p = welch(x, fs=fs, nperseg=nperseg, window="hann", noverlap=nperseg // 2)
    return f, p


# ---------- HR FROM SPECTRUM -----------------------------------------------
def hr_from_spectrum(f: np.ndarray, p: np.ndarray) -> float:
    """Find the dominant peak between 0.7 and 3.0 Hz (42-180 BPM)
    on the Welch PSD of the QRS-bandpassed signal. Return BPM."""
    band = (f >= 0.7) & (f <= 3.0)
    if not np.any(band):
        return float("nan")
    f_band = f[band]
    p_band = p[band]
    f_peak = f_band[int(np.argmax(p_band))]
    return f_peak * 60.0


# ---------- PLOTTING --------------------------------------------------------
def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.3)


def plot_full_spectrum(f, mag, fs, info, save):
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(f, mag, color="#1f77b4", linewidth=0.8)
    _style(ax, f"Single-sided FFT magnitude spectrum  |X(f)|/N  "
               f"-- record {info.record}, Fs = {fs:.0f} Hz",
           "Frequency (Hz)", "Magnitude (mV)")
    ax.set_xlim(0, fs / 2)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_zoom_spectrum(f, mag, info, save):
    fig, ax = plt.subplots(figsize=(11, 4))
    mask = f <= 50
    ax.plot(f[mask], mag[mask], color="#1f77b4", linewidth=0.9)
    _style(ax, f"Zoomed spectrum 0-50 Hz -- record {info.record}",
           "Frequency (Hz)", "Magnitude (mV)")
    ax.set_xlim(0, 50)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_annotated_spectrum(f, mag, hr_bpm_freq, info, save):
    """The hero plot — coloured bands for each ECG component."""
    fig, ax = plt.subplots(figsize=(12, 5))
    mask = f <= 60
    ax.plot(f[mask], mag[mask], color="#222", linewidth=1.0, zorder=4)

    # Coloured bands for each physiological / noise band
    bands = [
        (0.0,  0.5,  "#ff9999", "Baseline wander\n(< 0.5 Hz)"),
        (0.5,  10.0, "#9ecae1", "P / T waves\n(0.5-10 Hz)"),
        (1.0,  40.0, "#a1d99b", "QRS energy\n(1-40 Hz)"),
        (49.0, 51.0, "#ff7f0e", "50 Hz powerline"),
    ]
    for lo, hi, color, lbl in bands:
        ax.axvspan(lo, hi, alpha=0.25, color=color, label=lbl, zorder=1)

    # Mark the HR fundamental
    f_peak = hr_bpm_freq / 60.0
    ax.axvline(f_peak, color="red", linestyle="--", linewidth=1.5,
               label=f"HR fundamental @ {f_peak:.2f} Hz "
                     f"({hr_bpm_freq:.1f} BPM)")

    _style(ax, f"Annotated ECG spectrum -- record {info.record} "
               f"({info.classification})",
           "Frequency (Hz)", "Magnitude (mV)")
    ax.set_xlim(0, 60)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_welch_psd(f, p, info, save):
    fig, ax = plt.subplots(figsize=(11, 4))
    mask = f <= 50
    ax.semilogy(f[mask], p[mask], color="#2ca02c", linewidth=1.0)
    _style(ax, f"Welch power spectral density (Hann window, 8 s segments)"
               f" -- record {info.record}",
           "Frequency (Hz)", "PSD (mV²/Hz)")
    ax.set_xlim(0, 50)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


# ---------- MAIN ------------------------------------------------------------
def _load_csv(path):
    """Load (signal, fs, info) from a dashboard recordings/*.csv."""
    import csv
    t, v = [], []
    with open(path, "r") as f:
        r = csv.reader(f); next(r)
        for row in r:
            if len(row) < 2: continue
            try: t.append(float(row[0])); v.append(float(row[1]))
            except ValueError: continue
    t = np.array(t); v = np.array(v)
    fs = 1.0 / float(np.median(np.diff(t)))
    info = DatasetInfo(
        source="In-house ESP32-S3 + AD8232 hardware recording",
        record=os.path.basename(path),
        fs_hz=fs, duration_s=len(v)/fs, n_samples=len(v),
        lead_name="Lead I (RA / LA / RL placement)",
        classification="Healthy adult, resting (group member)",
        age="N/A (anonymised)", gender="N/A (anonymised)",
        url="(local file)",
    )
    return v, fs, info


def main():
    parser = argparse.ArgumentParser(description="Task 1B frequency-domain analysis")
    parser.add_argument("--record", default="100", help="MIT-BIH record id (default 100)")
    parser.add_argument("--duration", type=float, default=60.0,
                        help="Seconds of signal to analyse (default 60)")
    parser.add_argument("--lead", type=int, default=0)
    parser.add_argument("--hardware-csv", default=None,
                        help="If given, analyse this CSV from recordings/ instead of MIT-BIH")
    args = parser.parse_args()

    print("\n" + "=" * 72)
    print(" Task 1B  --  Frequency-Domain Analysis of ECG Signal")
    print("=" * 72)

    # --- 1. Load --------------------------------------------------------
    if args.hardware_csv:
        print(f"\n[1] Loading hardware CSV {args.hardware_csv} ...")
        sig, fs, info = _load_csv(args.hardware_csv)
        # Tag plot filenames so they don't overwrite the dataset run
        args.record = "hw_" + os.path.splitext(os.path.basename(args.hardware_csv))[0]
    else:
        print(f"\n[1] Loading record {args.record} from MIT-BIH ...")
        sig, fs, info = load_record(args.record, args.duration, args.lead)
    print(f"    fs = {fs} Hz, duration = {info.duration_s:.1f} s, "
          f"N = {info.n_samples} samples, lead = {info.lead_name}")

    # --- 2. Pre-process -------------------------------------------------
    print("\n[2] Pre-processing (DC removal + 0.5 Hz baseline-wander HP) ...")
    flt = ECGFilter(fs)
    pre = sig - np.mean(sig)
    pre = flt.remove_baseline(pre)

    # --- 3. FFT ---------------------------------------------------------
    print("\n[3] Computing FFT and Welch PSD ...")
    f_fft, mag_fft = fft_single_sided(pre, fs)
    f_welch, p_welch = welch_psd(pre, fs)

    # --- 4. Heart rate, two ways ---------------------------------------
    print("\n[4] Heart-rate verification: time domain vs frequency domain")

    # 4a. Time domain via Pan-Tompkins
    qrs = flt.qrs_filter(sig)
    disp = flt.display_filter(sig)
    r_locs = detect_r_peaks(qrs, disp, fs)
    rr_ms = rr_intervals_ms(r_locs, fs)
    hr_time = bpm_from_rr(rr_ms)
    sdnn = sdnn_ms(rr_ms)
    rmssd = rmssd_ms(rr_ms)
    pnn50 = pnn50_pct(rr_ms)
    print(f"    Time-domain HR         : {hr_time:6.2f} BPM   "
          f"(from {len(r_locs)} R-peaks)")
    print(f"    SDNN                   : {sdnn:6.2f} ms")
    print(f"    RMSSD                  : {rmssd:6.2f} ms")
    print(f"    pNN50                  : {pnn50:6.2f} %")

    # 4b. Frequency domain — peak in 0.7-3 Hz of QRS-band Welch PSD
    f_q, p_q = welch_psd(qrs, fs)
    hr_freq = hr_from_spectrum(f_q, p_q)
    print(f"    Frequency-domain HR    : {hr_freq:6.2f} BPM   "
          f"(peak @ {hr_freq/60:.3f} Hz)")

    err_pct = abs(hr_time - hr_freq) / hr_time * 100.0 if hr_time else float("nan")
    print(f"    Percentage error       : {err_pct:6.2f} %")

    # --- 5. Plots -------------------------------------------------------
    print("\n[5] Saving plots ...")
    p1 = os.path.join(RESULTS_DIR, f"01_full_spectrum_{args.record}.png")
    p2 = os.path.join(RESULTS_DIR, f"02_zoom_spectrum_{args.record}.png")
    p3 = os.path.join(RESULTS_DIR, f"03_annotated_spectrum_{args.record}.png")
    p4 = os.path.join(RESULTS_DIR, f"04_welch_psd_{args.record}.png")

    plot_full_spectrum(f_fft, mag_fft, fs, info, p1)
    plot_zoom_spectrum(f_fft, mag_fft, info, p2)
    plot_annotated_spectrum(f_fft, mag_fft, hr_freq, info, p3)
    plot_welch_psd(f_welch, p_welch, info, p4)
    for p in (p1, p2, p3, p4):
        print(f"    saved -> {p}")

    # --- 6. Dataset info table ------------------------------------------
    print("\n[6] Dataset information")
    print("    " + "-" * 60)
    for k, v in info.__dict__.items():
        print(f"    {k:18s}: {v}")

    print("\n" + "=" * 72)
    print(" DONE.  Use the four PNGs above as Output 4, 5, 6 and Welch in")
    print(" your Task 1B report section. The HR comparison goes in Output 7.")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
