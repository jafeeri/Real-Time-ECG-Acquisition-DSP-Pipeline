# Real-Time ECG Acquisition and DSP Pipeline (Python)

End-to-end electrocardiogram (ECG) acquisition, processing, and analysis
system built for the **EE-330 Digital Signal Processing** mini-project at
**NUST SEECS, Spring 2026**.

Hardware: **ESP32-S3 DevKitC-1 N16R8** + **AD8232** single-lead heart-rate
sensor.
Software: pure **Python 3** with `numpy`, `scipy`, `pyqtgraph`, `PyQt5`,
`pyserial`, `wfdb`, and `matplotlib`. No MATLAB required.

---

## What this project does

| Task | Scope | Code |
|---|---|---|
| **Task 1A** | Real-time ECG acquisition from ESP32 → PC; live PyQt dashboard showing rolling waveform, PQRST detection, single ECG cycle, heart rate (BPM), HRV (SDNN, RMSSD, pNN50), live FFT, Poincaré plot, tachogram | `src/gui/dashboard.py`, `src/dsp/`, `src/sources/`, `arduino/esp32_ecg/` |
| **Task 1B** | Frequency-domain analysis of MIT-BIH dataset + hardware recording: single-sided FFT, Welch PSD, annotated spectrum with band overlays, HR cross-verification (time vs frequency, ~0.8 % error) | `src/analysis/task1b_freq_domain.py` |
| **Task 2 — Stream A** | Classical denoising: FIR vs IIR comparison for HP / Notch / LP, group-delay plots, SNR before/after | `src/analysis/stream_a_denoise.py` |
| **Task 2 — Stream B** | Motion-artifact removal: STFT spectrograms at three window sizes, frame-based variance+kurtosis detector, three removal methods (interpolation / median / LMS adaptive) with quantitative comparison | `src/analysis/stream_b_motion.py` |
| **Task 2 — Stream C** | Multi-lead phase consistency: 12-lead PTB Diagnostic record, phase response and group delay of each filter, causal IIR vs zero-phase filtfilt, cross-correlation alignment analysis, clinical impact discussion | `src/analysis/stream_c_multilead.py` |

---

## Hardware

| Component | Quantity | Notes |
|---|---:|---|
| ESP32-S3 DevKitC-1 N16R8 (16 MB Flash, 8 MB PSRAM) | 1 | Native USB-CDC |
| AD8232 single-lead ECG breakout | 1 | Instrumentation amplifier + analogue bandpass |
| 3-snap Ag/AgCl ECG electrodes (red/yellow/green) | 3 | Pre-gelled disposable |
| 3.5 mm TRS ECG lead cable | 1 | Supplied with the AD8232 module |
| Half-size solderless breadboard | 1 | 400 tie-points |
| Jumper wires (M-F) | 3 | GND, 3.3 V, OUTPUT |
| USB-C cable | 1 | For ESP32 ↔ PC |

### Wiring

| AD8232 | ESP32-S3 |
|---|---|
| `GND` | any `GND` pin |
| `3.3v` | `3V3` pin *(NEVER 5V — AD8232 max is 3.6 V)* |
| `OUTPUT` | `GPIO 1` (ADC1_CH0) |
| `LO+`, `LO-`, `SDN` | leave disconnected |

### Electrode placement (Lead I)

- 🔴 **RA (red)** → just below the right collarbone
- 🟡 **LA (yellow)** → just below the left collarbone
- 🟢 **RL (green / reference)** → on the lower-left ribcage

---

## Getting started

### 1. Clone

```bash
git clone https://github.com/jafeeri/ecg-dsp-mini-project.git
cd ecg-dsp-mini-project
```

### 2. Set up a Python virtual environment

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Flash the ESP32 firmware

1. Open `arduino/esp32_ecg/esp32_ecg.ino` in **Arduino IDE 1.8+** or **2.x**.
2. Install the **esp32 by Espressif Systems** board package via Boards
   Manager (add `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
   to *File → Preferences → Additional boards manager URLs*).
3. **Tools → Board → ESP32S3 Dev Module**
4. **Tools → USB CDC On Boot → Enabled**
5. Plug the ESP32 in, pick the COM port, click **Upload**.

---

## Running

### Live dashboard (Task 1A)

```bash
python -m src.main
```

In the GUI: pick the data source (Simulator / MIT-BIH record / ESP32 Serial),
set the COM port if using hardware, click **Start**.

### Frequency-domain analysis (Task 1B)

```bash
# Dataset version
python -m src.analysis.task1b_freq_domain --record 100 --duration 60

# Hardware version (replace path with your CSV from recordings/)
python -m src.analysis.task1b_freq_domain --hardware-csv recordings/ecg_YYYYMMDD.csv
```

Plots are saved to `results/task1b/`.

### Stream A — Denoising

```bash
python -m src.analysis.stream_a_denoise --record 100 --duration 30 \
    --hardware-csv recordings/ecg_YYYYMMDD.csv
```

Outputs: filter magnitude + phase responses, group-delay curves,
before/after time and frequency plots, SNR summary table.
Plots saved to `results/stream_a/`.

### Stream B — Motion-artifact removal

```bash
python -m src.analysis.stream_b_motion --record 100 --duration 20 \
    --hardware-csv recordings/motion-artifact.csv
```

Outputs: STFT spectrograms (3 window sizes), frame-based detection
overlay, before/after plots for three removal methods, performance
metrics table. Plots saved to `results/stream_b/`.

### Stream C — Multi-lead phase consistency

```bash
python -m src.analysis.stream_c_multilead \
    --record patient001/s0010_re --duration 10
```

Pulls a 15-lead PTB Diagnostic record from PhysioNet (cached on first
run). Outputs: stacked lead plots, phase / group-delay responses,
causal vs zero-phase comparisons, cross-correlation plots, filter-
induced lag table. Plots saved to `results/stream_c/`.

### Standalone serial diagnostic

If you suspect the AD8232 is not producing real signal, run:

```bash
python diagnose_serial.py
```

Prints per-second min/max/mean of the raw 12-bit ADC stream for 15 s.
A healthy chest-electrode reading should give min ≈ 1500, max ≈ 3000,
mean ≈ 2048. Anything stuck at one value is a hardware fault.

---

## Project structure

```
.
├── arduino/
│   └── esp32_ecg/
│       └── esp32_ecg.ino         # ESP32-S3 firmware (250 Hz streamer)
│
├── src/
│   ├── main.py                   # Dashboard entry point
│   ├── config.py                 # Sampling rate, filter cutoffs, colours
│   │
│   ├── dsp/
│   │   ├── filters.py            # IIR notch + Butterworth bandpasses
│   │   ├── pan_tompkins.py       # R-peak detector
│   │   ├── pt_waves.py           # P / T wave delineation
│   │   ├── hrv.py                # SDNN, RMSSD, pNN50
│   │   └── noise.py              # Live noise-injection (for demo)
│   │
│   ├── sources/
│   │   ├── base.py               # ECGSource abstract base
│   │   ├── simulator.py          # Synthetic ECG generator
│   │   ├── mit_bih.py            # MIT-BIH replay (via wfdb)
│   │   └── serial_source.py     # ESP32 reader (pyserial)
│   │
│   ├── gui/
│   │   ├── dashboard.py          # PyQt5 + pyqtgraph dashboard
│   │   └── widgets.py            # Metric cards
│   │
│   └── analysis/
│       ├── task1b_freq_domain.py # Task 1B — FFT + Welch + HR x-verify
│       ├── stream_a_denoise.py   # Stream A — denoising pipeline
│       ├── stream_b_motion.py    # Stream B — motion-artifact removal
│       └── stream_c_multilead.py # Stream C — multi-lead phase analysis
│
├── docs/
│   
│
├── scripts/
│   └── build_report_docx.py      # Auto-fill the prof's .docx template
│
├── recordings/                   # CSV recordings + dashboard snapshots
├── results/                      # Generated analysis plots (PNGs)
├── data/                         # Cached PhysioNet datasets (auto-downloaded)
│
├── diagnose_serial.py            # Standalone COM-port sanity check
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Datasets

This project uses freely-available datasets from
[PhysioNet](https://physionet.org):

- **MIT-BIH Arrhythmia Database** — `mitdb`, 360 Hz, 48 records.
  https://physionet.org/content/mitdb/1.0.0/
- **PTB Diagnostic ECG Database** — `ptbdb`, 1000 Hz, 549 records,
  15 simultaneous leads. https://physionet.org/content/ptbdb/1.0.0/

Both are downloaded automatically by the `wfdb` Python package on first
use and cached under `data/`. They are **not** committed to this
repository (see `.gitignore`).

---

## Acknowledgements

- Pan & Tompkins (1985) — *A Real-Time QRS Detection Algorithm*, IEEE
  Trans. Biomedical Engineering, 32(3): 230-236.
- The PhysioNet / PhysioToolkit team for making decades of ECG data
  freely available.

---

## License 

This project is released for educational use only. No warranty
implied. The ECG analysis here is not a medical device and must not
be used for clinical diagnosis.
