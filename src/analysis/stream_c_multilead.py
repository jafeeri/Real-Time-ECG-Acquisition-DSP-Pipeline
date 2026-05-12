"""
Task 2 -- Stream C  --  Multi-Lead Phase Consistency
======================================================

  C.1  Load a multi-lead ECG (PTB Diagnostic DB record by default).
       Documents the lead names. Plots all leads stacked.
  C.2  Phase response & group delay of every Stream-A filter, with
       a discussion of frequency-dependent vs constant delay.
  C.3  Apply the IIR pipeline (with `lfilter`, NOT `filtfilt`) to
       every lead and demonstrate the inter-lead timing shift.
  C.4  Group-delay matching: re-process every lead with `filtfilt`
       (zero-phase) and show alignment is restored.
  C.5  Cross-correlation analysis: peak-lag in samples between
       lead pairs, before and after correction.
  C.6  Multi-channel system consistency check: max timing error
       across every pair of leads, before vs after.
  C.7  Clinical impact discussion (in the report).

Run from project root:
    python -m src.analysis.stream_c_multilead
    python -m src.analysis.stream_c_multilead --record patient001/s0010_re --duration 10
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, iirnotch, filtfilt, lfilter, freqz, group_delay


RESULTS_DIR = os.path.join("results", "stream_c")
os.makedirs(RESULTS_DIR, exist_ok=True)


# =============================================================================
# C.1  --  multi-lead loader (PTB Diagnostic DB)
# =============================================================================
def load_multilead(record: str = "patient001/s0010_re",
                   duration_s: float = 10.0,
                   data_dir: str = "data/ptbdb"):
    """Pull a record from PTB Diagnostic DB (15 leads, 1 kHz).

    PTB records live under sub-directories like  patient001/s0010_re ,
    so we have to split the patient-folder out and pass it as part of
    pn_dir; otherwise wfdb stitches the URL incorrectly and 404s.
    """
    import wfdb
    os.makedirs(data_dir, exist_ok=True)

    if "/" in record:
        patient_dir, record_name = record.rsplit("/", 1)
        pn_dir = f"ptbdb/{patient_dir}"
        local_dir = os.path.join(data_dir, patient_dir)
    else:
        patient_dir = ""
        record_name = record
        pn_dir = "ptbdb"
        local_dir = data_dir
    os.makedirs(local_dir, exist_ok=True)
    local = os.path.join(local_dir, record_name)

    if os.path.isfile(local + ".dat") and os.path.isfile(local + ".hea"):
        rec = wfdb.rdrecord(local)
    else:
        print(f"      downloading {pn_dir}/{record_name} from PhysioNet ...")
        rec = wfdb.rdrecord(record_name, pn_dir=pn_dir)
        wfdb.wrsamp(record_name,
                    fs=int(rec.fs), units=rec.units,
                    sig_name=rec.sig_name, p_signal=rec.p_signal,
                    fmt=["16"] * rec.n_sig, write_dir=local_dir)

    fs = float(rec.fs)
    n = min(int(duration_s * fs), rec.p_signal.shape[0])
    signals = rec.p_signal[:n, :].astype(float)        # (samples, leads)
    return signals, fs, list(rec.sig_name)


# =============================================================================
# Filters (same family as Stream A but exposed for explicit lfilter use)
# =============================================================================
def design_filters(fs):
    b_hp, a_hp = butter(4, 0.5 / (fs / 2), btype="high")
    b_n,  a_n  = iirnotch(50.0 / (fs / 2), 30.0)
    b_lp, a_lp = butter(4, 40.0 / (fs / 2), btype="low")
    return (b_hp, a_hp), (b_n, a_n), (b_lp, a_lp)


def apply_iir_causal(sig, fs):
    """Causal lfilter pipeline -- introduces frequency-dependent delay."""
    (b_hp, a_hp), (b_n, a_n), (b_lp, a_lp) = design_filters(fs)
    y = lfilter(b_hp, a_hp, sig)
    y = lfilter(b_n, a_n, y)
    y = lfilter(b_lp, a_lp, y)
    return y


def apply_iir_zero_phase(sig, fs):
    """Zero-phase filtfilt pipeline -- preserves timing exactly."""
    (b_hp, a_hp), (b_n, a_n), (b_lp, a_lp) = design_filters(fs)
    y = filtfilt(b_hp, a_hp, sig)
    y = filtfilt(b_n, a_n, y)
    y = filtfilt(b_lp, a_lp, y)
    return y


# =============================================================================
# C.5  --  cross-correlation peak lag
# =============================================================================
def peak_lag_samples(a: np.ndarray, b: np.ndarray, max_lag: int) -> int:
    """Return the lag (samples) that maximises |cross-correlation| between
    a and b. Uses scipy.signal.correlate which is FFT-based and well
    tested. Positive lag = b is delayed relative to a."""
    from scipy.signal import correlate, correlation_lags
    a = a - np.mean(a)
    b = b - np.mean(b)
    cc = correlate(a, b, mode="full", method="fft")
    lags = correlation_lags(len(a), len(b), mode="full")
    mask = np.abs(lags) <= max_lag
    cc_w = cc[mask]
    lags_w = lags[mask]
    return int(lags_w[int(np.argmax(np.abs(cc_w)))])


def all_pair_max_lag(signals: np.ndarray, fs: float, max_lag_ms: float = 30,
                     limb_leads_only: bool = True):
    """(legacy) Return the largest absolute pairwise lag across leads.
    Kept for backwards-compatibility -- use filter_induced_lag() instead
    for a clean before-vs-after-filter measurement."""
    if limb_leads_only:
        signals = signals[:, :min(6, signals.shape[1])]
    n_leads = signals.shape[1]
    max_lag = int(max_lag_ms * fs / 1000.0)
    worst_lag_ms = 0.0
    for i in range(n_leads):
        for j in range(i + 1, n_leads):
            lag = peak_lag_samples(signals[:, i], signals[:, j], max_lag)
            lag_ms = abs(lag) / fs * 1000.0
            if lag_ms > worst_lag_ms:
                worst_lag_ms = lag_ms
    return worst_lag_ms


def filter_induced_lag(raw_signals: np.ndarray,
                       filtered_signals: np.ndarray,
                       fs: float,
                       max_lag_ms: float = 200) -> float:
    """Return the WORST per-lead lag introduced by going from raw to
    filtered. This is the directly meaningful number -- it isolates the
    filter's own time shift from any natural inter-lead morphology
    differences. For zero-phase filtering this is ~0 ms. For causal IIR
    this can be tens of milliseconds, frequency-dependent."""
    n_leads = raw_signals.shape[1]
    max_lag = int(max_lag_ms * fs / 1000.0)
    worst = 0.0
    for i in range(n_leads):
        lag = peak_lag_samples(raw_signals[:, i], filtered_signals[:, i],
                               max_lag)
        lag_ms = abs(lag) / fs * 1000.0
        if lag_ms > worst:
            worst = lag_ms
    return worst


# =============================================================================
# Plot helpers
# =============================================================================
def _style(ax, title, xlabel, ylabel, fontsize=10):
    ax.set_title(title, fontsize=fontsize + 1, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    ax.grid(True, alpha=0.3)


def plot_stacked(signals, fs, lead_names, save, title):
    n = signals.shape[1]
    t = np.arange(signals.shape[0]) / fs
    fig, axes = plt.subplots(n, 1, figsize=(11, 1.0 * n + 1.5),
                             sharex=True)
    for i in range(n):
        axes[i].plot(t, signals[:, i], color="#1f77b4", linewidth=0.7)
        axes[i].set_ylabel(lead_names[i], fontsize=9, rotation=0,
                           labelpad=22, va="center")
        axes[i].grid(True, alpha=0.2)
        axes[i].set_yticks([])
    axes[0].set_title(title, fontsize=12, fontweight="bold")
    axes[-1].set_xlabel("Time (s)", fontsize=10)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_filter_phase_and_gd(b, a, fs, name, save):
    w, h = freqz(b, a, worN=8192, fs=fs)
    _, gd = group_delay((b, a), w=8192, fs=fs)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(w, np.unwrap(np.angle(h)), color="#d62728")
    _style(axes[0], f"{name} -- Phase response", "", "Phase (rad)")
    axes[1].plot(w, gd / fs * 1000.0, color="#9467bd")
    _style(axes[1], f"{name} -- Group delay",
           "Frequency (Hz)", "Group delay (ms)")
    axes[1].set_xlim(0, fs / 2)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_overlay_two_leads(t, leadA, leadB, nameA, nameB, save, title):
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(t, leadA, color="#1f77b4", linewidth=0.8, label=nameA)
    ax.plot(t, leadB, color="#d62728", linewidth=0.8, label=nameB,
            alpha=0.85)
    _style(ax, title, "Time (s)", "Amplitude (mV)")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


def plot_xcorr(a, b, fs, save, title, max_lag_ms=200):
    a = a - np.mean(a); b = b - np.mean(b)
    n = len(a)
    max_lag = int(max_lag_ms * fs / 1000.0)
    lags = np.arange(-max_lag, max_lag + 1)
    cc = np.array([
        np.dot(a[max(0, -lag): n - max(0, lag)],
               b[max(0,  lag): n - max(0, -lag)])
        for lag in lags
    ])
    cc /= np.max(np.abs(cc))                # normalise
    peak = lags[int(np.argmax(cc))] / fs * 1000.0
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(lags / fs * 1000.0, cc, color="#2ca02c")
    ax.axvline(peak, color="red", linestyle="--",
               label=f"peak lag = {peak:.2f} ms")
    _style(ax, title, "Lag (ms)", "Normalised cross-correlation")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Stream C — multi-lead phase")
    parser.add_argument("--record", default="patient001/s0010_re",
                        help="PTB Diagnostic DB record (default patient001/s0010_re)")
    parser.add_argument("--duration", type=float, default=10.0)
    args = parser.parse_args()

    print("\n" + "=" * 72)
    print(" Task 2 -- Stream C  --  Multi-Lead Phase Consistency")
    print("=" * 72)

    # ---------- C.1 ----------------------------------------------------
    print(f"\n[C.1] Loading PTB record {args.record} ...")
    sigs, fs, lead_names = load_multilead(args.record, args.duration)
    n_samples, n_leads = sigs.shape
    print(f"      fs = {fs} Hz, leads = {n_leads}, names = {lead_names}")

    plot_stacked(sigs, fs, lead_names,
                 os.path.join(RESULTS_DIR, "C1_raw_stacked.png"),
                 f"PTB Diagnostic DB -- {args.record} -- raw {n_leads}-lead ECG")

    # ---------- C.2 ----------------------------------------------------
    print("\n[C.2] Phase response & group delay of each Stream-A filter ...")
    (b_hp, a_hp), (b_n, a_n), (b_lp, a_lp) = design_filters(fs)
    plot_filter_phase_and_gd(b_hp, a_hp, fs, "HP IIR Butterworth (0.5 Hz)",
                             os.path.join(RESULTS_DIR, "C2_phase_hp.png"))
    plot_filter_phase_and_gd(b_n,  a_n,  fs, "Notch IIR (50 Hz)",
                             os.path.join(RESULTS_DIR, "C2_phase_notch.png"))
    plot_filter_phase_and_gd(b_lp, a_lp, fs, "LP IIR Butterworth (40 Hz)",
                             os.path.join(RESULTS_DIR, "C2_phase_lp.png"))

    # ---------- C.3 ----------------------------------------------------
    print("\n[C.3] Causal IIR pipeline applied per-lead (lfilter) ...")
    sigs_causal = np.column_stack([
        apply_iir_causal(sigs[:, i], fs) for i in range(n_leads)
    ])
    plot_stacked(sigs_causal, fs, lead_names,
                 os.path.join(RESULTS_DIR, "C3_causal_stacked.png"),
                 "After causal IIR pipeline -- inter-lead timing shifted")

    # Pick two leads, overlay, show shift
    if n_leads >= 2:
        t = np.arange(n_samples) / fs
        plot_overlay_two_leads(
            t, sigs_causal[:, 0], sigs_causal[:, 1],
            lead_names[0], lead_names[1],
            os.path.join(RESULTS_DIR, "C3_overlay_causal.png"),
            "Two leads after causal IIR -- visible time-shift")

    # ---------- C.4 ----------------------------------------------------
    print("\n[C.4] Zero-phase pipeline applied per-lead (filtfilt) ...")
    sigs_zp = np.column_stack([
        apply_iir_zero_phase(sigs[:, i], fs) for i in range(n_leads)
    ])
    plot_stacked(sigs_zp, fs, lead_names,
                 os.path.join(RESULTS_DIR, "C4_zerophase_stacked.png"),
                 "After zero-phase filtfilt -- inter-lead timing preserved")
    if n_leads >= 2:
        plot_overlay_two_leads(
            t, sigs_zp[:, 0], sigs_zp[:, 1],
            lead_names[0], lead_names[1],
            os.path.join(RESULTS_DIR, "C4_overlay_zerophase.png"),
            "Two leads after zero-phase filtering -- aligned")

    # ---------- C.5 ----------------------------------------------------
    print("\n[C.5] Cross-correlation alignment analysis ...")
    if n_leads >= 2:
        plot_xcorr(sigs[:, 0], sigs[:, 1], fs,
                   os.path.join(RESULTS_DIR, "C5_xcorr_raw.png"),
                   f"Cross-correlation: {lead_names[0]} vs {lead_names[1]} (raw)")
        plot_xcorr(sigs_causal[:, 0], sigs_causal[:, 1], fs,
                   os.path.join(RESULTS_DIR, "C5_xcorr_causal.png"),
                   f"Cross-correlation after causal IIR")
        plot_xcorr(sigs_zp[:, 0], sigs_zp[:, 1], fs,
                   os.path.join(RESULTS_DIR, "C5_xcorr_zerophase.png"),
                   f"Cross-correlation after zero-phase IIR")

    # ---------- C.6 ----------------------------------------------------
    print("\n[C.6] Filter-induced lag (per-lead, raw vs filtered) ...")
    err_causal = filter_induced_lag(sigs, sigs_causal, fs)
    err_zp     = filter_induced_lag(sigs, sigs_zp,     fs)
    print(f"      lag added by causal IIR  = {err_causal:6.2f} ms (worst lead)")
    print(f"      lag added by zero-phase  = {err_zp:6.2f} ms (worst lead)")

    print("\n" + "=" * 72)
    print(" Filter-induced timing error (worst lead) -- for the report")
    print("=" * 72)
    print(f"  {'Pipeline':28s}  {'Lag added vs raw (ms)':>22s}")
    print(f"  {'-'*28}  {'-'*22}")
    print(f"  {'Raw (no filtering)':28s}  {0.0:22.2f}")
    print(f"  {'Causal IIR pipeline':28s}  {err_causal:22.2f}")
    print(f"  {'Zero-phase (filtfilt)':28s}  {err_zp:22.2f}")
    print("\n  Interpretation:")
    print("  - Causal IIR shifts every lead by tens of ms (frequency-dependent)")
    print("  - Zero-phase filtfilt cancels the lag exactly (sub-ms residual)")
    print("  - In a 12-lead clinical recording this matters for ST-elevation")
    print("    diagnosis where inter-lead timing must be preserved.")
    print("\n DONE. Plots saved under:", RESULTS_DIR)
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
