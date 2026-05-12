"""Reusable GUI widgets — metric cards, the source/control bar, etc."""

from __future__ import annotations

from PyQt5 import QtCore, QtWidgets

from src import config


class MetricCard(QtWidgets.QFrame):
    """A panel that shows a labelled big number with an optional unit."""

    def __init__(self, title: str, unit: str = "", color: str = config.TEXT,
                 number_size: int = 42):
        super().__init__()
        self.setStyleSheet(
            f"QFrame {{ background-color: {config.PANEL}; border-radius: 8px; }}"
        )

        title_lbl = QtWidgets.QLabel(title)
        title_lbl.setStyleSheet(f"color: {config.MUTED}; font-size: 11px; font-weight: 600;")

        self.value_lbl = QtWidgets.QLabel("—")
        self.value_lbl.setStyleSheet(
            f"color: {color}; font-size: {number_size}px; font-weight: 800;"
        )
        self.value_lbl.setAlignment(QtCore.Qt.AlignBottom | QtCore.Qt.AlignLeft)

        self.unit_lbl = QtWidgets.QLabel(unit)
        self.unit_lbl.setStyleSheet(f"color: {config.MUTED}; font-size: 14px; font-weight: 500;")
        self.unit_lbl.setAlignment(QtCore.Qt.AlignBottom | QtCore.Qt.AlignLeft)

        bottom = QtWidgets.QHBoxLayout()
        bottom.setSpacing(6)
        bottom.addWidget(self.value_lbl, 0, QtCore.Qt.AlignBottom)
        bottom.addWidget(self.unit_lbl, 0, QtCore.Qt.AlignBottom)
        bottom.addStretch(1)

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(14, 10, 14, 10)
        v.setSpacing(2)
        v.addWidget(title_lbl)
        v.addLayout(bottom)

    def set_value(self, text: str):
        self.value_lbl.setText(text)


class SourceBar(QtWidgets.QFrame):
    """Top row: source picker, COM port, MIT-BIH record id, Start/Stop."""

    start_clicked = QtCore.pyqtSignal()
    stop_clicked = QtCore.pyqtSignal()
    record_clicked = QtCore.pyqtSignal(bool)  # True = start recording, False = stop
    snapshot_clicked = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setStyleSheet(
            f"QFrame {{ background-color: {config.PANEL}; border-radius: 8px; }}"
            f"QLabel {{ color: {config.TEXT}; font-size: 12px; }}"
            f"QComboBox, QLineEdit {{ background-color: {config.BG}; color: {config.TEXT};"
            f"  border: 1px solid {config.GRID}; border-radius: 4px; padding: 4px 6px; }}"
            f"QPushButton {{ background-color: #3a82f6; color: white; border: none;"
            f"  border-radius: 5px; padding: 7px 14px; font-weight: 600; }}"
            f"QPushButton:hover {{ background-color: #2563eb; }}"
            f"QPushButton#stop {{ background-color: #ef4444; }}"
            f"QPushButton#stop:hover {{ background-color: #dc2626; }}"
            f"QPushButton#snap {{ background-color: #475569; }}"
            f"QPushButton#snap:hover {{ background-color: #334155; }}"
        )

        self.source = QtWidgets.QComboBox()
        self.source.addItems(["Simulator", "MIT-BIH (record 100)", "ESP32 / Serial"])

        self.record = QtWidgets.QLineEdit("100")
        self.record.setFixedWidth(60)

        self.port = QtWidgets.QComboBox()
        self.port.setEditable(True)
        self.port.setFixedWidth(110)
        self._refresh_ports()

        self.refresh_btn = QtWidgets.QPushButton("↻")
        self.refresh_btn.setFixedWidth(32)
        self.refresh_btn.setObjectName("snap")
        self.refresh_btn.clicked.connect(self._refresh_ports)

        self.start_btn = QtWidgets.QPushButton("▶  Start")
        self.start_btn.clicked.connect(self.start_clicked)
        self.stop_btn = QtWidgets.QPushButton("■  Stop")
        self.stop_btn.setObjectName("stop")
        self.stop_btn.clicked.connect(self.stop_clicked)
        self.stop_btn.setEnabled(False)

        self.rec_btn = QtWidgets.QPushButton("●  Record")
        self.rec_btn.setObjectName("snap")
        self.rec_btn.setCheckable(True)
        self.rec_btn.toggled.connect(self.record_clicked)

        self.snap_btn = QtWidgets.QPushButton("⤓  Snapshot")
        self.snap_btn.setObjectName("snap")
        self.snap_btn.clicked.connect(self.snapshot_clicked)

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(14, 10, 14, 10)
        h.setSpacing(10)
        h.addWidget(QtWidgets.QLabel("Source:"))
        h.addWidget(self.source)
        h.addWidget(QtWidgets.QLabel("MIT record:"))
        h.addWidget(self.record)
        h.addWidget(QtWidgets.QLabel("COM:"))
        h.addWidget(self.port)
        h.addWidget(self.refresh_btn)
        h.addStretch(1)
        h.addWidget(self.rec_btn)
        h.addWidget(self.snap_btn)
        h.addWidget(self.start_btn)
        h.addWidget(self.stop_btn)

    def _refresh_ports(self):
        try:
            from src.sources.serial_source import list_ports
            ports = list_ports()
        except Exception:
            ports = []
        cur = self.port.currentText()
        self.port.clear()
        self.port.addItems(ports if ports else ["COM3"])
        if cur:
            self.port.setEditText(cur)

    def set_running(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.source.setEnabled(not running)
        self.record.setEnabled(not running)
        self.port.setEnabled(not running)


class NoisePanel(QtWidgets.QFrame):
    """Toggles for injecting realistic ECG noise — DSP-engineer-bait."""

    changed = QtCore.pyqtSignal()

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.setStyleSheet(
            f"QFrame {{ background-color: {config.PANEL}; border-radius: 8px; }}"
            f"QLabel {{ color: {config.TEXT}; font-size: 12px; }}"
            f"QCheckBox {{ color: {config.TEXT}; font-size: 12px; spacing: 6px; }}"
        )
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(14, 10, 14, 10)
        v.setSpacing(6)

        title = QtWidgets.QLabel("Noise Injection")
        title.setStyleSheet(f"color: {config.MUTED}; font-size: 11px; font-weight: 600;")
        v.addWidget(title)

        def make(label, attr):
            cb = QtWidgets.QCheckBox(label)
            cb.toggled.connect(lambda b, a=attr: (setattr(self.cfg, a, b), self.changed.emit()))
            v.addWidget(cb)
            return cb

        self.cb_pl = make("50 Hz powerline hum", "powerline")
        self.cb_bw = make("Baseline wander (breathing)", "baseline")
        self.cb_emg = make("EMG (muscle artifact)", "emg")
        self.cb_motion = make("Electrode motion bursts", "motion")
        v.addStretch(1)
