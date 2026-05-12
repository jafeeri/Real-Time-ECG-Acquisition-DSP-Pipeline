"""
ECG Real-Time Dashboard — main window.

Layout (top to bottom, left to right):
    Source bar                    [ Source | record | COM | Start | Record | Snapshot ]
    Row 1 (signals, scrolling):   Raw ECG  |  Filtered ECG (display band)
    Row 2:                        PQRST detection (filtered + P/R/T markers)
    Row 3 (analytics):            Median ECG cycle | FFT | Poincaré | Tachogram
    Right column:                 Heart rate / R-peaks / SDNN / RMSSD / pNN50 cards
                                   + Noise-injection panel
"""

from __future__ import annotations
import csv
import os
import time
from collections import deque

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtGui, QtWidgets

from src import config
from src.dsp.filters import ECGFilter
from src.dsp.pan_tompkins import detect_r_peaks
from src.dsp.pt_waves import detect_pqst, median_beat
from src.dsp.hrv import (rr_intervals_ms, sdnn_ms, rmssd_ms, pnn50_pct,
                         bpm_window, bpm_from_rr)
from src.dsp.noise import NoiseConfig, inject
from src.gui.widgets import MetricCard, SourceBar, NoisePanel
from src.sources.simulator import SimulatorSource


pg.setConfigOption("background", config.BG)
pg.setConfigOption("foreground", config.TEXT)
pg.setConfigOption("antialias", True)


def _styled_plot(title: str, ylabel: str, height: int | None = None) -> pg.PlotWidget:
    pw = pg.PlotWidget(title=title)
    pw.setLabel("bottom", "Time", units="s")
    pw.setLabel("left", ylabel)
    pw.showGrid(x=True, y=True, alpha=0.25)
    pw.getAxis("bottom").setPen(config.GRID)
    pw.getAxis("left").setPen(config.GRID)
    pw.setMouseEnabled(x=False, y=False)
    pw.hideButtons()
    pw.setMenuEnabled(False)
    if height:
        pw.setMinimumHeight(height)
    pw.getPlotItem().titleLabel.item.setDefaultTextColor(QtGui.QColor(config.TEXT))
    return pw


class Dashboard(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ECG Real-Time Dashboard — DSP Mini Project")
        self.resize(1500, 900)
        self.setStyleSheet(f"QMainWindow {{ background-color: {config.BG}; }}"
                           f"QLabel {{ color: {config.TEXT}; }}")

        # ---- State ----
        self.fs = config.DEFAULT_FS
        self.filt = ECGFilter(self.fs)
        self.noise_cfg = NoiseConfig()
        self.source = None
        self.running = False
        self.t_started = None

        # rolling buffers (raw with noise applied = what user sees as "raw")
        max_buf_sec = max(config.HRV_WINDOW_SEC + 5, config.DISPLAY_WINDOW_SEC + 5)
        self._max_buf_samples = int(self.fs * max_buf_sec)
        self.raw_buf = np.array([])
        self.t_buf = np.array([])

        # accumulated R-peak times (in seconds since start) — used for HRV
        self.r_times_all: list[float] = []
        self._last_bpm_calc_time = 0.0
        self._last_bpm = float("nan")

        # recording
        self._recording = False
        self._rec_file = None
        self._rec_writer = None

        self._build_ui()
        self._connect()

        # GUI refresh timer
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(int(1000 / config.GUI_REFRESH_HZ))
        self.timer.timeout.connect(self._tick)

    # ---------- UI ----------
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        # Top bar
        self.bar = SourceBar()
        outer.addWidget(self.bar)

        # Body: split between signal area (left) and metric cards (right)
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(8)
        outer.addLayout(body, 1)

        # ---- LEFT: signal plots ----
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(8)

        # Top row: raw + display-filtered side by side
        sigs_top = QtWidgets.QHBoxLayout()
        sigs_top.setSpacing(8)
        self.pw_raw = _styled_plot("Raw ECG (with injected noise)", "mV", 180)
        self.pw_filt = _styled_plot("Filtered ECG  —  0.5–40 Hz band + 50 Hz notch", "mV", 180)
        sigs_top.addWidget(self.pw_raw)
        sigs_top.addWidget(self.pw_filt)
        left.addLayout(sigs_top, 1)

        self.curve_raw = self.pw_raw.plot(pen=pg.mkPen(config.ACCENT_RAW, width=1.2))
        self.curve_filt = self.pw_filt.plot(pen=pg.mkPen(config.ACCENT_FILT, width=1.4))

        # Row 2: PQRST detection (full width)
        self.pw_pqrst = _styled_plot("PQRST Detection on filtered signal", "mV", 180)
        left.addWidget(self.pw_pqrst, 1)
        self.curve_pqrst = self.pw_pqrst.plot(pen=pg.mkPen("#9aa0a6", width=1.0))
        self.scatter_p = pg.ScatterPlotItem(size=9, brush=pg.mkBrush(config.ACCENT_P))
        self.scatter_r = pg.ScatterPlotItem(size=11, brush=pg.mkBrush(config.ACCENT_R))
        self.scatter_t = pg.ScatterPlotItem(size=9, brush=pg.mkBrush(config.ACCENT_T))
        for s in (self.scatter_p, self.scatter_r, self.scatter_t):
            self.pw_pqrst.addItem(s)

        # Row 3: analytics quartet
        analytics = QtWidgets.QHBoxLayout()
        analytics.setSpacing(8)

        self.pw_beat = _styled_plot("Median ECG cycle (PQRST)", "mV", 230)
        self.pw_beat.setLabel("bottom", "Time relative to R-peak", units="ms")
        self.curve_beat = self.pw_beat.plot(pen=pg.mkPen(config.ACCENT_FILT, width=2.4))
        self.scatter_beat = pg.ScatterPlotItem(size=11)
        self.pw_beat.addItem(self.scatter_beat)
        self._beat_text_items = []

        self.pw_fft = _styled_plot("FFT  —  raw vs filtered", "Magnitude (dB)", 230)
        self.pw_fft.setLabel("bottom", "Frequency", units="Hz")
        self.curve_fft_raw = self.pw_fft.plot(pen=pg.mkPen(config.ACCENT_RAW, width=1.2),
                                              name="raw")
        self.curve_fft_filt = self.pw_fft.plot(pen=pg.mkPen(config.ACCENT_FILT, width=1.6),
                                               name="filtered")
        self.pw_fft.addLegend(offset=(-10, 5))

        self.pw_poin = _styled_plot("Poincaré plot (RRₙ vs RRₙ₊₁)", "RRₙ₊₁ (ms)", 230)
        self.pw_poin.setLabel("bottom", "RRₙ", units="ms")
        self.scatter_poin = pg.ScatterPlotItem(
            size=8, brush=pg.mkBrush(config.ACCENT_RMSSD), pen=None
        )
        self.pw_poin.addItem(self.scatter_poin)
        self.pw_poin.plot([300, 1500], [300, 1500], pen=pg.mkPen("#555", style=QtCore.Qt.DashLine))

        self.pw_tach = _styled_plot("Tachogram (instantaneous HR)", "BPM", 230)
        self.pw_tach.setLabel("bottom", "Time", units="s")
        self.curve_tach = self.pw_tach.plot(pen=pg.mkPen(config.ACCENT_HR, width=1.6),
                                            symbol="o", symbolSize=4,
                                            symbolBrush=config.ACCENT_HR)

        analytics.addWidget(self.pw_beat)
        analytics.addWidget(self.pw_fft)
        analytics.addWidget(self.pw_poin)
        analytics.addWidget(self.pw_tach)
        left.addLayout(analytics, 1)

        body.addLayout(left, 4)

        # ---- RIGHT: metric column ----
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(8)
        right.setContentsMargins(0, 0, 0, 0)

        self.card_hr = MetricCard("Average Heart Rate (10 s)", "BPM",
                                  config.ACCENT_HR, number_size=58)
        self.card_hr.setMinimumHeight(120)

        self.card_rpeaks = MetricCard("R-peaks detected (this session)", "",
                                      config.ACCENT_RAW, number_size=32)
        self.card_sdnn = MetricCard("HRV — SDNN  (1 min)", "ms",
                                    config.ACCENT_SDNN, number_size=34)
        self.card_rmssd = MetricCard("HRV — RMSSD  (1 min)", "ms",
                                     config.ACCENT_RMSSD, number_size=34)
        self.card_pnn50 = MetricCard("HRV — pNN50  (1 min)", "%",
                                     config.ACCENT_T, number_size=34)
        self.card_status = MetricCard("Signal quality / status", "",
                                      config.MUTED, number_size=18)

        for c in (self.card_hr, self.card_rpeaks, self.card_sdnn,
                  self.card_rmssd, self.card_pnn50, self.card_status):
            right.addWidget(c)

        self.noise_panel = NoisePanel(self.noise_cfg)
        right.addWidget(self.noise_panel)
        right.addStretch(1)

        # Wrap right column in a fixed-width container so cards don't get squashed.
        right_w = QtWidgets.QWidget()
        right_w.setLayout(right)
        right_w.setFixedWidth(310)
        body.addWidget(right_w, 0)

        # initial axis ranges
        self.pw_raw.setXRange(0, config.DISPLAY_WINDOW_SEC)
        self.pw_filt.setXRange(0, config.DISPLAY_WINDOW_SEC)
        self.pw_pqrst.setXRange(0, config.DISPLAY_WINDOW_SEC)
        self.pw_beat.setXRange(-300, 500)
        self.pw_fft.setXRange(0, 60)
        self.pw_poin.setXRange(400, 1400); self.pw_poin.setYRange(400, 1400)

    def _connect(self):
        self.bar.start_clicked.connect(self.start)
        self.bar.stop_clicked.connect(self.stop)
        self.bar.snapshot_clicked.connect(self.snapshot)
        self.bar.record_clicked.connect(self.toggle_recording)

    # ---------- Source plumbing ----------
    def _make_source(self):
        sel = self.bar.source.currentText()
        if sel.startswith("MIT-BIH"):
            from src.sources.mit_bih import MITBIHSource
            rec = self.bar.record.text().strip() or "100"
            return MITBIHSource(record=rec)
        if sel.startswith("ESP32"):
            from src.sources.serial_source import SerialSource
            port = self.bar.port.currentText().strip() or "COM3"
            return SerialSource(port=port)
        return SimulatorSource(fs=self.fs)

    def _reset_state(self):
        self.raw_buf = np.array([])
        self.t_buf = np.array([])
        self.r_times_all = []
        self._last_bpm_calc_time = 0.0
        self._last_bpm = float("nan")

    def start(self):
        try:
            self.source = self._make_source()
            self.source.start()
        except Exception as e:                                       # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Cannot start source", str(e))
            return
        # reconfigure filter for source's sample rate
        self.fs = self.source.fs
        self.filt = ECGFilter(self.fs)
        self._max_buf_samples = int(self.fs * (config.HRV_WINDOW_SEC + 5))
        self._reset_state()
        self.t_started = time.monotonic()
        self.running = True
        self.bar.set_running(True)
        self.card_status.set_value(f"Streaming @ {int(self.fs)} Hz from {self.source.name}")
        self.timer.start()

    def stop(self):
        self.timer.stop()
        if self.source is not None:
            try: self.source.stop()
            except Exception: pass
        self.running = False
        self.bar.set_running(False)
        self.card_status.set_value("Stopped")
        if self._recording:
            self.toggle_recording(False)
            self.bar.rec_btn.setChecked(False)

    # ---------- Recording ----------
    def toggle_recording(self, on: bool):
        if on and not self._recording:
            os.makedirs("recordings", exist_ok=True)
            path = os.path.join("recordings", time.strftime("ecg_%Y%m%d_%H%M%S.csv"))
            self._rec_file = open(path, "w", newline="")
            self._rec_writer = csv.writer(self._rec_file)
            self._rec_writer.writerow(["t_s", "raw_mV"])
            self._recording = True
            self.card_status.set_value(f"REC → {os.path.basename(path)}")
        elif not on and self._recording:
            self._recording = False
            try: self._rec_file.close()
            except Exception: pass
            self._rec_file = None
            self._rec_writer = None
            self.card_status.set_value("Recording saved")

    def snapshot(self):
        os.makedirs("recordings", exist_ok=True)
        path = os.path.join("recordings", time.strftime("dashboard_%Y%m%d_%H%M%S.png"))
        pix = self.grab()
        pix.save(path)
        self.card_status.set_value(f"Snapshot → {os.path.basename(path)}")

    # ---------- Main loop ----------
    def _tick(self):
        if not self.running or self.source is None:
            return
        chunk = self.source.read_chunk()
        if len(chunk) == 0:
            return

        # Append to buffers.
        # IMPORTANT: continue time stamps from the LAST t_buf value, not from
        # len(raw_buf)/fs -- otherwise after the buffer is trimmed (at
        # ~HRV_WINDOW_SEC+5), len(raw_buf)/fs is BEHIND elapsed time and the
        # X-axis jumps backwards, producing overlapping waveforms on screen.
        if len(self.t_buf):
            last_t = float(self.t_buf[-1])
        else:
            last_t = -1.0 / self.fs
        new_t = last_t + (1 + np.arange(len(chunk))) / self.fs

        # Inject noise (post-source — simulates analog interference + lets the user
        # see filters working live)
        chunk_noisy = inject(np.asarray(chunk, dtype=float), self.fs,
                             new_t[0] if len(new_t) else 0.0, self.noise_cfg)

        if self._recording and self._rec_writer is not None:
            for ts, v in zip(new_t, chunk_noisy):
                self._rec_writer.writerow([f"{ts:.5f}", f"{v:.6f}"])

        self.raw_buf = np.concatenate([self.raw_buf, chunk_noisy])
        self.t_buf = np.concatenate([self.t_buf, new_t])
        # Trim to a few minutes max
        if len(self.raw_buf) > self._max_buf_samples:
            cut = len(self.raw_buf) - self._max_buf_samples
            self.raw_buf = self.raw_buf[cut:]
            self.t_buf = self.t_buf[cut:]

        self._refresh_plots()

    def _refresh_plots(self):
        if len(self.raw_buf) < int(self.fs):
            return

        win = int(config.DISPLAY_WINDOW_SEC * self.fs)
        raw_view = self.raw_buf[-win:]
        t_view = self.t_buf[-win:]

        # full-buffer filtering for accurate R-peak detection;
        # window-only for plots is fine because filtfilt over 10s @ 360Hz is cheap.
        filt_full = self.filt.display_filter(self.raw_buf)
        qrs_full = self.filt.qrs_filter(self.raw_buf)
        filt_view = filt_full[-win:]

        # ---- Raw / Filtered scrolling traces ----
        self.curve_raw.setData(t_view, raw_view)
        self.curve_filt.setData(t_view, filt_view)
        self.pw_raw.setXRange(t_view[0], t_view[-1], padding=0)
        self.pw_filt.setXRange(t_view[0], t_view[-1], padding=0)

        # ---- R-peak detection on whole buffer ----
        r_locs_buf = detect_r_peaks(qrs_full, filt_full, self.fs)
        if len(r_locs_buf):
            r_times_buf = r_locs_buf / self.fs + (self.t_buf[0] if len(self.t_buf) else 0.0)
        else:
            r_times_buf = np.array([])

        # Update accumulator: we only ADD peaks newer than the last one we knew about.
        if len(r_times_buf):
            last_known = self.r_times_all[-1] if self.r_times_all else -np.inf
            new_rs = [t for t in r_times_buf if t > last_known + 0.05]
            self.r_times_all.extend(new_rs)
        n_total_r = len(self.r_times_all)
        self.card_rpeaks.set_value(str(n_total_r))

        # ---- PQRST overlay (on visible window only) ----
        win_start = self.t_buf[0] if len(self.t_buf) else 0.0
        view_first_t = t_view[0]
        # restrict to visible window
        r_in_view = r_locs_buf[r_locs_buf >= len(self.raw_buf) - win]
        if len(r_in_view):
            pqst = detect_pqst(filt_full, r_in_view, self.fs)
            t_offset = win_start
            self.curve_pqrst.setData(t_view, filt_view)
            self.pw_pqrst.setXRange(t_view[0], t_view[-1], padding=0)

            def _spots(idxs):
                idxs = idxs[idxs >= 0]
                return [{"pos": (i / self.fs + t_offset, filt_full[i])} for i in idxs]
            self.scatter_p.setData(_spots(pqst["p"]))
            self.scatter_r.setData(_spots(r_in_view))
            self.scatter_t.setData(_spots(pqst["t"]))
        else:
            self.curve_pqrst.setData(t_view, filt_view)
            self.scatter_p.setData([]); self.scatter_r.setData([]); self.scatter_t.setData([])

        # ---- BPM (every 10 s, per spec) ----
        elapsed = self.t_buf[-1] if len(self.t_buf) else 0.0
        if elapsed - self._last_bpm_calc_time >= config.BPM_WINDOW_SEC or np.isnan(self._last_bpm):
            recent = [t for t in self.r_times_all if t >= elapsed - config.BPM_WINDOW_SEC]
            if len(recent) >= 2:
                rr = np.diff(recent) * 1000.0
                self._last_bpm = bpm_from_rr(rr)
                self._last_bpm_calc_time = elapsed
        bpm_text = "—" if np.isnan(self._last_bpm) else f"{self._last_bpm:.1f}"
        self.card_hr.set_value(bpm_text)

        # ---- HRV (after 1 min, per spec) ----
        rr_all_ms = np.diff(self.r_times_all) * 1000.0 if len(self.r_times_all) > 1 else np.array([])
        # restrict to last 60 s for the published metrics
        if len(rr_all_ms):
            cutoff = elapsed - config.HRV_WINDOW_SEC
            r_arr = np.asarray(self.r_times_all)
            mask = r_arr[1:] >= cutoff
            rr_last_min = rr_all_ms[mask]
        else:
            rr_last_min = np.array([])

        ready_for_hrv = elapsed >= config.HRV_WINDOW_SEC and len(rr_last_min) > 1
        if ready_for_hrv:
            self.card_sdnn.set_value(f"{sdnn_ms(rr_last_min):.1f}")
            self.card_rmssd.set_value(f"{rmssd_ms(rr_last_min):.1f}")
            self.card_pnn50.set_value(f"{pnn50_pct(rr_last_min):.1f}")
        else:
            remaining = max(0, int(config.HRV_WINDOW_SEC - elapsed))
            for c in (self.card_sdnn, self.card_rmssd, self.card_pnn50):
                c.set_value(f"… {remaining}s")

        # ---- Median beat ----
        r_buf_idx = r_locs_buf
        t_ms, beat = median_beat(filt_full, r_buf_idx, self.fs)
        if len(beat):
            self.curve_beat.setData(t_ms, beat)
            self._render_beat_landmarks(t_ms, beat)

        # ---- FFT (raw vs filtered, last visible window) ----
        self._render_fft(raw_view, filt_view)

        # ---- Poincaré ----
        if len(rr_all_ms) > 1:
            self.scatter_poin.setData(rr_all_ms[:-1], rr_all_ms[1:])
            mn = min(rr_all_ms.min(), 400)
            mx = max(rr_all_ms.max(), 1100)
            self.pw_poin.setXRange(mn - 50, mx + 50, padding=0)
            self.pw_poin.setYRange(mn - 50, mx + 50, padding=0)

        # ---- Tachogram ----
        if len(self.r_times_all) > 1:
            r_arr = np.asarray(self.r_times_all)
            inst_hr = 60.0 / np.diff(r_arr)
            self.curve_tach.setData(r_arr[1:], inst_hr)
            self.pw_tach.setXRange(max(0, elapsed - 60), elapsed + 1, padding=0)

    def _render_beat_landmarks(self, t_ms: np.ndarray, beat: np.ndarray):
        # Remove old text labels
        for txt in self._beat_text_items:
            self.pw_beat.removeItem(txt)
        self._beat_text_items.clear()

        def near(t_target_ms):
            return int(np.argmin(np.abs(t_ms - t_target_ms)))

        r_idx = near(0)
        # P: max in [-200,-80] ms
        p_mask = (t_ms >= -200) & (t_ms <= -80)
        p_idx = int(np.where(p_mask)[0][np.argmax(beat[p_mask])]) if p_mask.any() else None
        # T: max in [120, 400] ms
        t_mask = (t_ms >= 120) & (t_ms <= 400)
        t_idx = int(np.where(t_mask)[0][np.argmax(beat[t_mask])]) if t_mask.any() else None
        # Q: min in [-60, 0] ms
        q_mask = (t_ms >= -60) & (t_ms < 0)
        q_idx = int(np.where(q_mask)[0][np.argmin(beat[q_mask])]) if q_mask.any() else None
        # S: min in [0, 80] ms
        s_mask = (t_ms > 0) & (t_ms <= 80)
        s_idx = int(np.where(s_mask)[0][np.argmin(beat[s_mask])]) if s_mask.any() else None

        spots = []
        for idx, color in [(r_idx, config.ACCENT_R), (p_idx, config.ACCENT_P),
                           (t_idx, config.ACCENT_T), (q_idx, config.ACCENT_Q),
                           (s_idx, config.ACCENT_S)]:
            if idx is None: continue
            spots.append({"pos": (t_ms[idx], beat[idx]),
                          "brush": pg.mkBrush(color), "size": 13})
        self.scatter_beat.setData(spots)

        # Letter labels
        for label, idx, color in [
            ("R", r_idx, config.ACCENT_R), ("P", p_idx, config.ACCENT_P),
            ("T", t_idx, config.ACCENT_T), ("Q", q_idx, config.ACCENT_Q),
            ("S", s_idx, config.ACCENT_S)
        ]:
            if idx is None: continue
            txt = pg.TextItem(label, color=color, anchor=(0.5, 1.2))
            txt.setPos(t_ms[idx], beat[idx])
            font = QtGui.QFont(); font.setBold(True); font.setPointSize(11)
            txt.setFont(font)
            self.pw_beat.addItem(txt)
            self._beat_text_items.append(txt)

    def _render_fft(self, raw_view: np.ndarray, filt_view: np.ndarray):
        n = len(raw_view)
        if n < 64: return
        win = np.hanning(n)
        f = np.fft.rfftfreq(n, d=1.0 / self.fs)
        def db(x):
            spec = np.abs(np.fft.rfft(x * win)) + 1e-12
            return 20 * np.log10(spec / spec.max())
        # only show 0–60 Hz (where the action is)
        mask = f <= 60
        self.curve_fft_raw.setData(f[mask], db(raw_view)[mask])
        self.curve_fft_filt.setData(f[mask], db(filt_view)[mask])
        self.pw_fft.setXRange(0, 60, padding=0)
        self.pw_fft.setYRange(-60, 5, padding=0)

    # cleanup
    def closeEvent(self, ev):
        if self.running:
            self.stop()
        super().closeEvent(ev)
