"""Вкладка «Фаза»: графики, спектр и сравнение каналов."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QGridLayout, QHBoxLayout, QLabel, QSplitter, QVBoxLayout, QWidget,
)
from scipy.signal import welch

from . import theme


def _short_date(value: str | None) -> str:
    if not value:
        return ""
    try:
        return datetime.fromisoformat(value).strftime("%d.%m.%Y %H:%M")
    except ValueError:
        return str(value)[:16]


class PhaseView(QWidget):
    compareRequested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data: dict[str, Any] | None = None
        self._entry: dict[str, Any] | None = None
        self._compare: dict[str, Any] | None = None
        self._dark = False
        self._loading = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        top = QHBoxLayout()
        self.info = QLabel("Фаза ещё не рассчитана")
        self.info.setObjectName("metrics")
        self.info.setTextFormat(Qt.TextFormat.RichText)
        top.addWidget(self.info, 1)
        self.badge = QLabel("")
        self.badge.setObjectName("badge")
        top.addWidget(self.badge)
        layout.addLayout(top)

        metrics = QGridLayout()
        metrics.setHorizontalSpacing(18)
        metrics.setVerticalSpacing(2)
        self.metrics = [QLabel("—") for _ in range(6)]
        for i, label in enumerate(self.metrics):
            label.setObjectName("metrics")
            label.setTextFormat(Qt.TextFormat.RichText)
            metrics.addWidget(label, i // 3, i % 3)
        layout.addLayout(metrics)

        compare_row = QHBoxLayout()
        compare_row.addWidget(QLabel("Сравнить с:"))
        self.compare_combo = QComboBox()
        self.compare_combo.setMinimumWidth(240)
        self.compare_combo.currentIndexChanged.connect(self._compare_changed)
        compare_row.addWidget(self.compare_combo)
        compare_row.addStretch(1)
        self.hint = QLabel("")
        self.hint.setObjectName("hint")
        compare_row.addWidget(self.hint)
        layout.addLayout(compare_row)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.phase_plot = pg.PlotWidget()
        self.amp_plot = pg.PlotWidget()
        self.spec_plot = pg.PlotWidget()
        for pw in (self.phase_plot, self.amp_plot, self.spec_plot):
            pw.setMouseEnabled(x=True, y=True)
            pw.getViewBox().setMouseMode(pg.ViewBox.RectMode)
            pw.setMinimumHeight(130)
            splitter.addWidget(pw)
        splitter.setSizes([300, 190, 220])
        layout.addWidget(splitter, 1)
        self.legend = self.phase_plot.addLegend(offset=(10, 10))
        self.apply_theme(False)
        self.clear()

    # ---------- данные ----------
    def set_result(self, data: dict[str, Any], entry: dict[str, Any]) -> None:
        self._data = data
        self._entry = entry
        self._compare = None
        self._render()

    def set_compare_runs(self, runs: list[dict[str, Any]], current_id: str | None) -> None:
        self._loading = True
        self.compare_combo.clear()
        self.compare_combo.addItem("— нет —", None)
        for run in runs:
            if run.get("id") == current_id:
                continue
            channel = run.get("channel") or (run.get("channels") or ["?"])[0]
            label = f"{channel} · {_short_date(run.get('created'))}"
            if run.get("legacy"):
                label += " · старый"
            self.compare_combo.addItem(label, run.get("id"))
        self.compare_combo.setCurrentIndex(0)
        self._loading = False
        self._compare = None

    def set_compare_data(self, data: dict[str, Any] | None) -> None:
        self._compare = data
        self._render()

    def _compare_changed(self) -> None:
        if self._loading:
            return
        run_id = self.compare_combo.currentData()
        self.compareRequested.emit(run_id or "")

    # ---------- отрисовка ----------
    def _render(self) -> None:
        if self._data is None:
            return
        dark = self._dark
        fg = theme.text_color(dark)
        data = self._data
        entry = self._entry or {}
        t = np.asarray(data["t"], dtype=float) * 1e3
        phase = np.asarray(data["phase"], dtype=float)
        fs = float(data.get("fs") or 0.0)
        meta = data.get("meta") or {}
        metrics = meta.get("metrics") or entry.get("summary") or {}
        channel = data.get("channel") or entry.get("channel") or ""
        shot = entry.get("shot") or ""
        created = _short_date(entry.get("created"))
        self.info.setText(
            f"<b>{html.escape(str(channel))}</b> · {html.escape(str(shot))}"
            + (f" · {created}" if created else "")
            + (f" · <span style='color:#64748b'>{html.escape(str(entry.get('id', '')))}</span>"
               if entry.get("id") else "")
        )
        self.badge.setText("старый файл" if entry.get("legacy") else "результат")
        self.badge.setObjectName("badge" if entry.get("legacy") else "badgeAccent")
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)

        self.phase_plot.clear()
        self.legend = self.phase_plot.addLegend(offset=(10, 10))
        phase_raw = data.get("phase_raw")
        if phase_raw is not None and np.size(phase_raw) == phase.size:
            self.phase_plot.plot(t, np.asarray(phase_raw, dtype=float),
                                 pen=pg.mkPen(theme.GRAY, width=1),
                                 name="до фильтра")
        self.phase_plot.plot(t, phase, pen=pg.mkPen(theme.BLUE, width=1.5),
                             name="после фильтра")
        if self._compare is not None and "phase" in self._compare:
            tc = np.asarray(self._compare["t"], dtype=float) * 1e3
            pc = np.asarray(self._compare["phase"], dtype=float)
            name = f"сравнение: {self._compare.get('channel') or ''}".strip()
            self.phase_plot.plot(tc, pc, pen=pg.mkPen(theme.AMBER, width=1.2,
                                                      style=Qt.PenStyle.DashLine),
                                 name=name)
        self.phase_plot.setXRange(float(t[0]), float(t[-1]), padding=0.01)
        self.phase_plot.setTitle(f"Фаза · {channel}", color=fg, size="10pt")
        self.phase_plot.setLabel("bottom", "Время, мс")
        self.phase_plot.setLabel("left", "Фаза, рад")

        amp = data.get("amp")
        self.amp_plot.clear()
        if amp is not None:
            amp = np.asarray(amp, dtype=float)
            self.amp_plot.plot(t, amp, pen=pg.mkPen(theme.TEAL, width=1.0))
            if amp.size > 20:
                lo, hi = np.percentile(amp, [1, 99])
                pad = max((hi - lo) * 0.35, 1e-12)
                self.amp_plot.setYRange(float(lo - pad), float(hi + pad), padding=0)
            self.amp_plot.setTitle("Огибающая", color=fg, size="10pt")
        else:
            self.amp_plot.setTitle("Огибающая недоступна", color=fg, size="10pt")
        self.amp_plot.setXRange(float(t[0]), float(t[-1]), padding=0.01)
        self.amp_plot.setLabel("bottom", "Время, мс")
        self.amp_plot.setLabel("left", "Амплитуда, В")

        self.spec_plot.clear()
        self.spec_plot.setLogMode(y=True)
        band = float(metrics.get("band") or 0.0)
        low = float(metrics.get("low") or 0.0)
        if fs > 0 and phase.size >= 32:
            nper = int(min(4096, phase.size))
            f, pxx = welch(phase, fs=fs, nperseg=nper, noverlap=nper // 2)
            self.spec_plot.plot(f[1:], np.maximum(pxx[1:], 1e-30),
                                pen=pg.mkPen("#475569", width=1))
            if low > 0:
                line = pg.InfiniteLine(pos=low, angle=90, movable=False,
                                       pen=pg.mkPen(theme.AMBER, width=1,
                                                    style=Qt.PenStyle.DashLine))
                self.spec_plot.addItem(line)
            if band > 0:
                line = pg.InfiniteLine(pos=band, angle=90, movable=False,
                                       pen=pg.mkPen(theme.CRIMSON, width=1,
                                                    style=Qt.PenStyle.DashLine))
                self.spec_plot.addItem(line)
            span = max(2.0 * band, 20.0 * max(low, 1.0), 2000.0)
            self.spec_plot.setXRange(0.0, min(fs / 2.0, span), padding=0.01)
            self.spec_plot.setLabel("left", "рад²/Гц (лог)")
        self.spec_plot.setTitle("Спектр фазы", color=fg, size="10pt")
        self.spec_plot.setLabel("bottom", "Частота, Гц")
        for pw in (self.phase_plot, self.amp_plot, self.spec_plot):
            theme.style_plot(pw, dark, title=None)
            pw.showGrid(x=True, y=True, alpha=theme.grid_alpha(dark))

        fc = float(data.get("fc") or (entry.get("resolved") or {}).get("fc") or 0.0)
        std = float(np.std(phase))
        ptp = float(np.ptp(phase))
        mod = float(metrics.get("amp_mod") or 0.0)
        values = [
            ("f<sub>0</sub>", f"{fc / 1e6:.6f} МГц" if fc else "—"),
            ("f<sub>фазы</sub>", f"{fs / 1e3:.3f} кГц"),
            ("отсчётов", f"{phase.size}"),
            ("СКО фазы", f"{std:.4g} рад"),
            ("размах", f"{ptp:.4g} рад"),
            ("модуляция", f"{mod * 100:.2f} %" if mod else "—"),
        ]
        for label, (name, value) in zip(self.metrics, values):
            label.setText(
                f"<span style='color:#64748b'>{name}:</span> <b>{value}</b>"
            )

    def clear(self) -> None:
        self._data = None
        self._entry = None
        self._compare = None
        for pw in (self.phase_plot, self.amp_plot, self.spec_plot):
            pw.clear()
        self.phase_plot.setTitle("Фаза ещё не рассчитана", color=theme.text_color(self._dark))
        self.amp_plot.setTitle("")
        self.spec_plot.setTitle("")
        self.info.setText("Фаза ещё не рассчитана — выберите запись и нажмите «Рассчитать фазу».")
        self.badge.setText("")
        for label in self.metrics:
            label.setText("")

    def apply_theme(self, dark: bool) -> None:
        self._dark = dark
        for pw in (self.phase_plot, self.amp_plot, self.spec_plot):
            theme.style_plot(pw, dark)
        if self._data is not None:
            self._render()

