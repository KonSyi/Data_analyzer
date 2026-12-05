"""Вкладка «Плотность»: предпросмотр фаз, N_e и dL."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QGridLayout, QHBoxLayout, QLabel, QPushButton, QSplitter, QVBoxLayout,
    QWidget,
)

from . import theme


def _short_date(value: str | None) -> str:
    if not value:
        return ""
    try:
        return datetime.fromisoformat(value).strftime("%d.%m.%Y %H:%M")
    except ValueError:
        return str(value)[:16]


class DensityView(QWidget):
    regionChanged = Signal(float, float)
    runRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._dark = False
        self._mode = "empty"
        self._preview_data: tuple[dict, dict, str, str] | None = None
        self._result: dict[str, Any] | None = None
        self._entry: dict[str, Any] | None = None
        self._guard = False
        self._hints: dict[pg.PlotWidget, pg.TextItem] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        top = QHBoxLayout()
        self.info = QLabel("Плотность ещё не рассчитана")
        self.info.setObjectName("metrics")
        self.info.setTextFormat(Qt.TextFormat.RichText)
        top.addWidget(self.info, 1)
        self.btn_run = QPushButton("Рассчитать")
        self.btn_run.setObjectName("primary")
        self.btn_run.setToolTip("Двухцветная интерферометрия по выбранной паре каналов")
        self.btn_run.clicked.connect(self.runRequested.emit)
        self.btn_run.setEnabled(False)
        top.addWidget(self.btn_run)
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

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.ne_plot = pg.PlotWidget()
        self.dl_plot = pg.PlotWidget()
        self.ph_plot = pg.PlotWidget()
        for pw in (self.ne_plot, self.dl_plot, self.ph_plot):
            pw.setMouseEnabled(x=True, y=True)
            pw.getViewBox().setMouseMode(pg.ViewBox.RectMode)
            pw.setMinimumHeight(130)
            splitter.addWidget(pw)
        splitter.setSizes([280, 240, 260])
        layout.addWidget(splitter, 1)

        self.regions: list[pg.LinearRegionItem] = []
        for pw in (self.ne_plot, self.dl_plot, self.ph_plot):
            region = pg.LinearRegionItem(values=(0.0, 0.1), movable=True,
                                         brush=pg.mkBrush(245, 158, 11, 30),
                                         pen=pg.mkPen(theme.AMBER, width=1))
            region.setZValue(10)
            region.sigRegionChanged.connect(lambda r=region: self._region_moved(r))
            region.sigRegionChangeFinished.connect(self._region_finished)
            pw.addItem(region)
            self.regions.append(region)
        self.apply_theme(False)
        self.clear()

    # ---------- подсказки ----------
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
            self._hints[pw] = item

    # ---------- регион ----------
    def _region_moved(self, source: pg.LinearRegionItem) -> None:
        if self._guard:
            return
        values = source.getRegion()
        self._guard = True
        for region in self.regions:
            if region is not source:
                region.setRegion(values)
        self._guard = False

    def _region_finished(self) -> None:
        if self._guard:
            return
        start, end = self.regions[0].getRegion()
        self.regionChanged.emit(start * 1e-3, end * 1e-3)

    def set_ref_window(self, start_s: float, end_s: float) -> None:
        if self._mode == "empty":
            return
        self._guard = True
        for region in self.regions:
            region.setRegion((start_s * 1e3, end_s * 1e3))
        self._guard = False

    def current_ref_window(self) -> tuple[float, float]:
        start, end = self.regions[0].getRegion()
        return start * 1e-3, end * 1e-3

    # ---------- данные ----------
    def set_preview(self, data_a: dict[str, Any], data_b: dict[str, Any],
                    ref_start: float | None, ref_end: float | None,
                    label_a: str = "A", label_b: str = "B") -> None:
        self._mode = "preview"
        self._preview_data = (data_a, data_b, label_a, label_b)
        self._result = None
        self._entry = None
        self.btn_run.setEnabled(True)
        if ref_start is not None and ref_end is not None:
            self._guard = True
            for region in self.regions:
                region.setRegion((ref_start * 1e3, ref_end * 1e3))
            self._guard = False
        self._render()

    def set_result(self, data: dict[str, Any], entry: dict[str, Any]) -> None:
        self._mode = "result"
        self._result = data
        self._entry = entry
        self._preview_data = None
        self.btn_run.setEnabled(True)
        summary = data.get("summary") or entry.get("summary") or {}
        if (summary.get("ref_mode") == "window"
                and summary.get("ref_start") is not None
                and summary.get("ref_end") is not None):
            self._guard = True
            for region in self.regions:
                region.setRegion((float(summary["ref_start"]) * 1e3,
                                  float(summary["ref_end"]) * 1e3))
            self._guard = False
        self._render()

    # ---------- отрисовка ----------
    def _render(self) -> None:
        dark = self._dark
        fg = theme.text_color(dark)
        for pw in (self.ne_plot, self.dl_plot, self.ph_plot):
            pw.clear()
            pw.addItem(self._region_for(pw))
            theme.style_plot(pw, dark, title=None)
        self.ne_plot.setLabel("left", "Ne, 10^17 м^-2")
        self.ne_plot.setLabel("bottom", "Время, мс")
        self.dl_plot.setLabel("left", "dL, нм")
        self.dl_plot.setLabel("bottom", "Время, мс")
        self.ph_plot.setLabel("left", "Фаза, рад")
        self.ph_plot.setLabel("bottom", "Время, мс")
        self._hints.clear()

        if self._mode == "preview" and self._preview_data is not None:
            a, b, label_a, label_b = self._preview_data
            t1 = np.asarray(a["t"], dtype=float) * 1e3
            t2 = np.asarray(b["t"], dtype=float) * 1e3
            p1 = np.asarray(a["phase"], dtype=float)
            p2 = np.asarray(b["phase"], dtype=float)
            start = max(float(t1[0]), float(t2[0]))
            end = min(float(t1[-1]), float(t2[-1]))
            self.ph_plot.plot(t1, p1, pen=pg.mkPen(theme.BLUE, width=1.2),
                              name=label_a)
            self.ph_plot.plot(t2, p2, pen=pg.mkPen(theme.AMBER, width=1.2),
                              name=label_b)
            self.ph_plot.addLegend(offset=(10, 10))
            for pw in (self.ne_plot, self.dl_plot):
                self._set_hint(pw, "Ne и dL появятся после расчёта")
            for pw in (self.ne_plot, self.dl_plot, self.ph_plot):
                pw.setXRange(start, end, padding=0.01)
            self.ne_plot.setTitle("Плотность электронов — выберите опорное окно",
                                  color=fg, size="10pt")
            self.dl_plot.setTitle("Изменение длины пути", color=fg, size="10pt")
            self.ph_plot.setTitle("Фазы каналов — выделите участок без плазмы",
                                  color=fg, size="10pt")
            self.info.setText(
                f"<b>{html.escape(label_a)} + {html.escape(label_b)}</b> · "
                "предпросмотр: выберите опорное окно на нижнем графике"
            )
            self.badge.setText("подготовка")
            self.badge.setObjectName("badge")
            self.badge.style().unpolish(self.badge)
            self.badge.style().polish(self.badge)
            ref_start, ref_end = self.current_ref_window()
            values = [
                ("φ A, СКО", f"{np.std(p1):.4g} рад"),
                ("φ B, СКО", f"{np.std(p2):.4g} рад"),
                ("окно", f"{(end - start):.3f} мс"),
                ("привязка", f"{ref_start * 1e3:+.3f}…{ref_end * 1e3:+.3f} мс"),
                ("", ""),
                ("", ""),
            ]
            self._set_metrics(values)
            return

        if self._mode != "result" or self._result is None:
            return
        data = self._result
        entry = self._entry or {}
        t = np.asarray(data["t"], dtype=float) * 1e3
        ne = np.asarray(data["Ne"], dtype=float)
        dl = np.asarray(data["dL"], dtype=float)
        p1 = np.asarray(data["dphi1"], dtype=float)
        p2 = np.asarray(data["dphi2"], dtype=float)
        summary = data.get("summary") or entry.get("summary") or {}
        params = data.get("params") or entry.get("params") or {}
        detrend = bool(summary.get("detrend") or params.get("detrend"))
        channels = entry.get("channels") or []
        ch1 = channels[0] if channels else "A"
        ch2 = channels[1] if len(channels) > 1 else "B"
        l1 = float(data.get("lambda1") or 0.0) * 1e9
        l2 = float(data.get("lambda2") or 0.0) * 1e9

        self.ne_plot.plot(t, ne * 1e-17, pen=pg.mkPen(theme.CRIMSON, width=1.1))
        zero = pg.InfiniteLine(pos=0.0, angle=0, movable=False,
                               pen=pg.mkPen("#94a3b8", width=0.8))
        self.ne_plot.addItem(zero)
        self.dl_plot.plot(t, dl * 1e9, pen=pg.mkPen(theme.TEAL, width=1.1))
        self.ph_plot.plot(t, p1, pen=pg.mkPen(theme.BLUE, width=1.0), name=f"φ {ch1}")
        self.ph_plot.plot(t, p2, pen=pg.mkPen(theme.AMBER, width=1.0), name=f"φ {ch2}")
        self.ph_plot.addLegend(offset=(10, 10))
        for pw in (self.ne_plot, self.dl_plot, self.ph_plot):
            pw.setXRange(float(t[0]), float(t[-1]), padding=0.01)
        self.ne_plot.setTitle(
            f"Плотность электронов · {ch1} {l1:.0f} нм + {ch2} {l2:.2f} нм",
            color=fg, size="10pt")
        self.dl_plot.setTitle("Изменение длины пути (общий дрейф)", color=fg, size="10pt")
        self.ph_plot.setTitle(
            "Фазы каналов после привязки"
            + (" и снятия тренда" if detrend else ""),
            color=fg, size="10pt")
        created = _short_date(entry.get("created"))
        mode_key = str(summary.get("ref_mode", params.get("ref_mode", "—")))
        mode_txt = {"window": "окно", "median": "медиана записи",
                    "none": "без привязки"}.get(mode_key, mode_key)
        self.info.setText(
            f"<b>{ch1} + {ch2}</b> · λ {l1:.0f} / {l2:.2f} нм"
            + (f" · {created}" if created else "")
            + f" · привязка: {html.escape(mode_txt)}"
            + (" · тренд по окну" if detrend else "")
        )
        self.badge.setText("старый файл" if entry.get("legacy") else "результат")
        self.badge.setObjectName("badge" if entry.get("legacy") else "badgeAccent")
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)
        contrast = float(summary.get("ne_contrast") or 0.0)
        values = [
            ("N<sub>e</sub> среднее", f"{np.mean(ne) * 1e-17:+.3f}·10<sup>17</sup> м<sup>-2</sup>"),
            ("N<sub>e</sub> СКО", f"{np.std(ne) * 1e-17:.3f}·10<sup>17</sup> м<sup>-2</sup>"),
            ("N<sub>e</sub> размах", f"{np.ptp(ne) * 1e-17:.2f}·10<sup>17</sup> м<sup>-2</sup>"),
            ("dL СКО", f"{np.std(dl) * 1e9:.3f} нм"),
            ("dL размах", f"{np.ptp(dl) * 1e9:.2f} нм"),
            ("контраст N<sub>e</sub>", f"{contrast * 100:.1f} %"),
        ]
        self._set_metrics(values)

    def _region_for(self, pw: pg.PlotWidget) -> pg.LinearRegionItem:
        idx = (self.ne_plot, self.dl_plot, self.ph_plot).index(pw)
        return self.regions[idx]

    def _set_metrics(self, values) -> None:
        for label, (name, value) in zip(self.metrics, values):
            if not name:
                label.setText("")
                continue
            label.setText(f"<span style='color:#64748b'>{name}:</span> <b>{value}</b>")

    def clear(self) -> None:
        self._mode = "empty"
        self._preview_data = None
        self._result = None
        self._entry = None
        self.btn_run.setEnabled(False)
        for pw in (self.ne_plot, self.dl_plot, self.ph_plot):
            pw.clear()
            pw.addItem(self._region_for(pw))
        self.ne_plot.setTitle("Плотность электронов", color=theme.text_color(self._dark))
        self.dl_plot.setTitle("Изменение длины пути")
        self.ph_plot.setTitle("Фазы каналов — появятся после выбора пары")
        self.info.setText("Плотность ещё не рассчитана — выберите два канала с разными λ.")
        self.badge.setText("")
        for label in self.metrics:
            label.setText("")
        self._set_hint(self.ph_plot, "Выберите каналы A и B справа")

    def apply_theme(self, dark: bool) -> None:
        self._dark = dark
        for pw in (self.ne_plot, self.dl_plot, self.ph_plot):
            theme.style_plot(pw, dark)
        if self._mode != "empty":
            self._render()
        else:
            self.clear()

