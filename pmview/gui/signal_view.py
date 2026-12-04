"""Вкладка «Сигнал»: огибающая всей записи, фрагмент и спектр."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QSplitter,
    QVBoxLayout, QWidget,
)

from .. import spectra
from . import theme


def _spin_ms(lo: float, hi: float, value: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(lo, hi)
    box.setDecimals(4)
    box.setSingleStep(0.05)
    box.setSuffix(" мс")
    box.setValue(value)
    box.setKeyboardTracking(False)
    return box


class SignalView(QWidget):
    regionChanged = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._info = None
        self._x = None
        self._preview: dict[str, Any] | None = None
        self._dark = False
        self._guard = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Фрагмент:"))
        self.start_spin = _spin_ms(-1e6, 1e6, 0.0)
        self.length_spin = _spin_ms(0.0001, 1e6, 0.2)
        self.btn_show = QPushButton("Показать")
        self.btn_show.clicked.connect(self._update_fragment)
        self.start_spin.editingFinished.connect(self._fragment_from_spins)
        self.length_spin.editingFinished.connect(self._fragment_from_spins)
        bar.addWidget(self.start_spin)
        bar.addWidget(QLabel("длина"))
        bar.addWidget(self.length_spin)
        bar.addWidget(self.btn_show)
        bar.addStretch(1)
        self.hint = QLabel("Выделение на графике — фрагмент")
        self.hint.setObjectName("hint")
        bar.addWidget(self.hint)
        layout.addLayout(bar)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.env_plot = pg.PlotWidget()
        self.frag_plot = pg.PlotWidget()
        self.spec_plot = pg.PlotWidget()
        for pw in (self.env_plot, self.frag_plot, self.spec_plot):
            pw.showGrid(x=True, y=True, alpha=0.22)
            pw.setMouseEnabled(x=True, y=False)
            pw.getViewBox().setMouseMode(pg.ViewBox.RectMode)
            pw.setMinimumHeight(130)
            splitter.addWidget(pw)
        splitter.setSizes([280, 220, 240])
        layout.addWidget(splitter, 1)

        self._hints: dict[pg.PlotWidget, pg.TextItem] = {}
        self._build_curves()
        self.region = pg.LinearRegionItem(values=(0.0, 0.2), movable=True,
                                          brush=pg.mkBrush(59, 130, 246, 28),
                                          pen=pg.mkPen("#3b82f6", width=1))
        self.region.setZValue(10)
        self.region.sigRegionChangeFinished.connect(self._region_finished)
        self.env_plot.addItem(self.region)
        self.fc_line = pg.InfiniteLine(angle=90, movable=False,
                                       pen=pg.mkPen(theme.AMBER, width=1,
                                                    style=Qt.PenStyle.DashLine))
        self.fc_line.setZValue(9)
        self.spec_plot.addItem(self.fc_line)
        self.trigger_line = pg.InfiniteLine(angle=90, movable=False,
                                            pen=pg.mkPen("#94a3b8", width=1,
                                                         style=Qt.PenStyle.DotLine))
        self.env_plot.addItem(self.trigger_line)
        self.apply_theme(False)
        self._show_placeholders()
        self.set_enabled(False)

    def _set_hint(self, pw: pg.PlotWidget, text: str | None) -> None:
        old = self._hints.pop(pw, None)
        if old is not None:
            try:
                pw.removeItem(old)
            except Exception:  # noqa: BLE001
                pass
        if text:
            item = pg.TextItem(text, color="#94a3b8", anchor=(0.5, 0.5))
            pw.addItem(item)
            try:
                vb = pw.getViewBox().viewRange()
                item.setPos((vb[0][0] + vb[0][1]) / 2, (vb[1][0] + vb[1][1]) / 2)
            except Exception:  # noqa: BLE001
                pass
            self._hints[pw] = item

    def _show_placeholders(self) -> None:
        self._set_hint(self.env_plot, "Откройте запись в списке слева")
        self._set_hint(self.frag_plot, "Фрагмент сигнала")
        self._set_hint(self.spec_plot, "Спектр сигнала")

    # ---------- кривые ----------
    def _build_curves(self) -> None:
        self.env_min = pg.PlotDataItem(pen=pg.mkPen("#93c5fd", width=1))
        self.env_max = pg.PlotDataItem(pen=pg.mkPen("#93c5fd", width=1))
        self.env_mean = pg.PlotDataItem(pen=pg.mkPen(theme.BLUE, width=1.2))
        self.env_fill = pg.FillBetweenItem(self.env_min, self.env_max,
                                           brush=pg.mkBrush(59, 130, 246, 38))
        self.env_plot.addItem(self.env_fill)
        self.env_plot.addItem(self.env_min)
        self.env_plot.addItem(self.env_max)
        self.env_plot.addItem(self.env_mean)

    def set_record(self, info, x, preview: dict[str, Any]) -> None:
        self._info = info
        self._x = x
        self._preview = preview
        self._guard = True
        for pw in (self.env_plot, self.frag_plot, self.spec_plot):
            self._set_hint(pw, None)
        t0 = float(info.t0 or 0.0)
        dur = float(info.duration or (x.size / info.fs if info.fs else 0.0))
        t1 = t0 + dur
        for spin in (self.start_spin, self.length_spin):
            spin.setRange(-1e6, 1e6)
        self.start_spin.setRange(t0, max(t0, t1 - 1e-6))
        self.length_spin.setRange(0.0005, max(0.001, dur * 1e3))
        env_t = np.asarray(preview["env_t"], dtype=float) * 1e3
        self.env_min.setData(env_t, np.asarray(preview["env_min"]))
        self.env_max.setData(env_t, np.asarray(preview["env_max"]))
        self.env_mean.setData(env_t, np.asarray(preview["env_mean"]))
        self.env_plot.setXRange(t0 * 1e3, t1 * 1e3, padding=0.005)
        self.trigger_line.setPos(0.0)
        self.trigger_line.setVisible(t0 <= 0.0 <= t1)
        fc = float(preview.get("fc") or 0.0)
        f_mhz = np.asarray(preview["f"], dtype=float) / 1e6
        psd = np.asarray(preview["psd_db"], dtype=float)
        self.spec_plot.clear()
        self.spec_plot.addItem(self.fc_line)
        self.spec_plot.plot(f_mhz, psd, pen=pg.mkPen(theme.BLUE, width=1))
        fs_mhz = float(preview.get("fs") or 0.0) / 1e6
        xmax = min(fs_mhz / 2.0, 250.0) if fs_mhz else 250.0
        self.spec_plot.setXRange(0.0, xmax, padding=0.01)
        top = float(np.max(psd)) if psd.size else 0.0
        self.spec_plot.setYRange(top - 110.0, top + 6.0, padding=0)
        if fc:
            self.fc_line.setPos(fc / 1e6)
            self.fc_line.setVisible(True)
        else:
            self.fc_line.setVisible(False)
        # фрагмент по умолчанию — вокруг триггера
        length_ms = min(0.25, max(0.001, dur * 1e3))
        start_ms = 0.0 if t0 <= 0.0 <= t1 else t0 * 1e3
        start_ms = min(max(start_ms, t0 * 1e3), max(t0 * 1e3, t1 * 1e3 - length_ms))
        self.start_spin.setValue(start_ms)
        self.length_spin.setValue(length_ms)
        self.region.setRegion((start_ms, start_ms + length_ms))
        self._guard = False
        self.apply_titles()
        self._update_fragment()
        self.set_enabled(True)

    def clear(self) -> None:
        self._info = None
        self._x = None
        self._preview = None
        self.env_min.setData([], [])
        self.env_max.setData([], [])
        self.env_mean.setData([], [])
        self.spec_plot.clear()
        self.spec_plot.addItem(self.fc_line)
        self.frag_plot.clear()
        self._show_placeholders()
        self.set_enabled(False)

    def apply_titles(self) -> None:
        fg = theme.text_color(self._dark)
        self.env_plot.setTitle("Огибающая всей записи (min / max)", color=fg, size="10pt")
        n = 0
        if self._info is not None:
            n = int(round((self.length_spin.value() * 1e-3) * (self._info.fs or 0)))
        self.frag_plot.setTitle(f"Фрагмент сигнала · {n:,} отсчётов".replace(",", " "),
                                color=fg, size="10pt")
        self.spec_plot.setTitle("Спектр сигнала (оценка Уэлча)", color=fg, size="10pt")
        self.env_plot.setLabel("left", "Сигнал, В")
        self.env_plot.setLabel("bottom", "Время, мс")
        self.frag_plot.setLabel("left", "Сигнал, В")
        self.frag_plot.setLabel("bottom", "Время, мс")
        self.spec_plot.setLabel("left", "дБ")
        self.spec_plot.setLabel("bottom", "Частота, МГц")

    # ---------- фрагмент ----------
    def _fragment_from_spins(self) -> None:
        self.region.setRegion((self.start_spin.value(),
                               self.start_spin.value() + self.length_spin.value()))
        self._update_fragment()

    def _update_fragment(self) -> None:
        if self._info is None or self._x is None:
            return
        fs = float(self._info.fs or 0.0)
        if fs <= 0:
            return
        t0 = float(self._info.t0 or 0.0)
        start = self.start_spin.value() * 1e-3
        length = max(self.length_spin.value() * 1e-3, 1e-6)
        i0 = int(round((start - t0) * fs))
        i1 = int(round((start + length - t0) * fs))
        i0 = max(0, min(self._x.size - 2, i0))
        i1 = max(i0 + 2, min(self._x.size, i1))
        n = i1 - i0
        self._set_hint(self.frag_plot, None)
        self.frag_plot.clear()
        if n > 2_000_000:
            bins = 20000
            t, mn, mx, mean = spectra.envelope(self._x[i0:i1], fs,
                                               t0 + i0 / fs, bins=bins)
            x = t * 1e3
            self.frag_plot.plot(x, mn, pen=pg.mkPen("#93c5fd", width=1))
            self.frag_plot.plot(x, mx, pen=pg.mkPen("#93c5fd", width=1))
            self.frag_plot.plot(x, mean, pen=pg.mkPen(theme.BLUE, width=1.2))
        else:
            x = (t0 + np.arange(i0, i1) / fs) * 1e3
            y = np.asarray(self._x[i0:i1], dtype=np.float32)
            item = self.frag_plot.plot(x.astype(np.float32), y,
                                       pen=pg.mkPen(theme.BLUE, width=1))
            item.setDownsampling(auto=True, method="peak")
            item.setClipToView(True)
        self.frag_plot.setXRange(start * 1e3, (start + length) * 1e3, padding=0.01)
        self.apply_titles()
        self.frag_plot.setLabel("bottom", "Время, мс")
        self.frag_plot.setLabel("left", "Сигнал, В")

    def _region_finished(self) -> None:
        if self._guard or self._info is None:
            return
        try:
            start, end = self.region.getRegion()
        except Exception:  # noqa: BLE001
            return
        self._guard = True
        self.start_spin.setValue(start)
        self.length_spin.setValue(max(0.0005, end - start))
        self._guard = False
        self._update_fragment()
        self.regionChanged.emit(start * 1e-3, end * 1e-3)

    # ---------- интерфейс ----------
    def region_seconds(self) -> tuple[float, float]:
        start, end = self.region.getRegion()
        return start * 1e-3, end * 1e-3

    def set_region(self, start_s: float, end_s: float) -> None:
        self._guard = True
        self.region.setRegion((start_s * 1e3, end_s * 1e3))
        self.start_spin.setValue(start_s * 1e3)
        self.length_spin.setValue(max(0.0005, (end_s - start_s) * 1e3))
        self._guard = False
        self._update_fragment()

    def set_enabled(self, enabled: bool) -> None:
        for w in (self.start_spin, self.length_spin, self.btn_show):
            w.setEnabled(enabled)

    def apply_theme(self, dark: bool) -> None:
        self._dark = dark
        for pw in (self.env_plot, self.frag_plot, self.spec_plot):
            theme.style_plot(pw, dark)
        self.apply_titles()
        if self._info is not None:
            self._update_fragment()

