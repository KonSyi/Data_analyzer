"""Вкладка «Результаты»: галерея сохранённых расчётов с быстрым просмотром."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap, QTextOption
from PySide6.QtWidgets import (
    QComboBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QPushButton, QSizePolicy, QSplitter, QTextBrowser,
    QVBoxLayout, QWidget,
)

from .. import config


def _short_date(value: str | None) -> str:
    if not value:
        return ""
    try:
        return datetime.fromisoformat(value).strftime("%d.%m %H:%M")
    except ValueError:
        return str(value)[:16]


class ResultsView(QWidget):
    openRun = Signal(str)
    deleteRun = Signal(str)
    openPath = Signal(str)
    importLegacyRequested = Signal()
    refreshRequested = Signal()

    def __init__(self, resolver: Callable[[dict, str], Path | None], parent=None):
        super().__init__(parent)
        self._resolver = resolver
        self._runs: list[dict[str, Any]] = []
        self._icons: dict[str, QIcon] = {}
        self._selected: dict[str, Any] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        bar = QHBoxLayout()
        self.kind_filter = QComboBox()
        self.kind_filter.addItem("Все расчёты", "all")
        self.kind_filter.addItem("Фаза", "demod")
        self.kind_filter.addItem("Плотность", "density")
        self.kind_filter.currentIndexChanged.connect(lambda *_: self._rebuild())
        self.search = QLineEdit()
        self.search.setPlaceholderText("Фильтр по каналу, файлу, id…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda *_: self._rebuild())
        self.btn_refresh = QPushButton("Обновить")
        self.btn_refresh.clicked.connect(self.refreshRequested)
        self.btn_import = QPushButton("Импорт")
        self.btn_import.setToolTip("Добавить в список старые *.phase.npz и *_density.npz из Data")
        self.btn_import.clicked.connect(self.importLegacyRequested)
        bar.addWidget(QLabel("Показать:"))
        bar.addWidget(self.kind_filter)
        bar.addWidget(self.search, 1)
        layout.addLayout(bar)
        bar2 = QHBoxLayout()
        bar2.addWidget(self.btn_refresh)
        bar2.addWidget(self.btn_import)
        bar2.addStretch(1)
        layout.addLayout(bar2)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setIconSize(QSize(170, 113))
        self.list.setGridSize(QSize(190, 165))
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.setSpacing(5)
        self.list.setWordWrap(True)
        self.list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentItemChanged.connect(self._selection_changed)
        self.list.itemDoubleClicked.connect(self._open_selected)
        splitter.addWidget(self.list)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.preview = QLabel("Выберите расчёт")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(120, 220)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored,
                                   QSizePolicy.Policy.Preferred)
        self.preview.setObjectName("hint")
        rl.addWidget(self.preview)
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(False)
        self.details.setWordWrapMode(QTextOption.WrapMode.WrapAnywhere)
        self.details.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.details.setMinimumWidth(280)
        self.details.setSizePolicy(QSizePolicy.Policy.Ignored,
                                   QSizePolicy.Policy.Expanding)
        rl.addWidget(self.details, 1)
        buttons = QGridLayout()
        self.btn_open = QPushButton("Открыть")
        self.btn_open.setObjectName("primary")
        self.btn_open.clicked.connect(self._open_selected)
        self.btn_png = QPushButton("PNG")
        self.btn_png.clicked.connect(self._open_png)
        self.btn_dir = QPushButton("Папка")
        self.btn_dir.clicked.connect(self._open_dir)
        self.btn_delete = QPushButton("Удалить")
        self.btn_delete.setObjectName("danger")
        self.btn_delete.clicked.connect(self._delete_selected)
        buttons.addWidget(self.btn_open, 0, 0)
        buttons.addWidget(self.btn_png, 0, 1)
        buttons.addWidget(self.btn_dir, 1, 0)
        buttons.addWidget(self.btn_delete, 1, 1)
        rl.addLayout(buttons)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([520, 480])
        layout.addWidget(splitter, 1)
        self._update_buttons()

    # ---------- список ----------
    def set_runs(self, runs: list[dict[str, Any]], select_id: str | None = None) -> None:
        self._runs = list(runs)
        self._rebuild(select_id=select_id)

    def _rebuild(self, select_id: str | None = None) -> None:
        kind = self.kind_filter.currentData()
        text = self.search.text().strip().lower()
        current_id = select_id or (self._selected or {}).get("id")
        self.list.blockSignals(True)
        self.list.clear()
        shown = 0
        for run in self._runs:
            if kind and kind != "all" and run.get("kind") != kind:
                continue
            haystack = " ".join(str(run.get(k, "")) for k in
                                ("label", "id", "shot", "source", "channel")).lower()
            if text and text not in haystack:
                continue
            item = QListWidgetItem()
            kind_name = "Фаза" if run.get("kind") == "demod" else "Плотность"
            label = run.get("label") or run.get("id", "")
            item.setText(f"{label} · {_short_date(run.get('created'))}\n{kind_name}")
            item.setData(Qt.ItemDataRole.UserRole, run.get("id"))
            item.setToolTip(self._tooltip(run))
            icon = self._icon(run)
            if icon is not None:
                item.setIcon(icon)
            self.list.addItem(item)
            shown += 1
            if current_id and run.get("id") == current_id:
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)
        if self.list.currentItem() is None and self.list.count():
            self.list.setCurrentRow(0)
        elif self.list.count() == 0:
            self._selected = None
            self.details.setHtml(
                "<p style='color:#64748b'>Пока нет сохранённых расчётов. "
                "Запустите демодуляцию или импортируйте старые файлы из Data.</p>")
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Нет результатов")
            self._update_buttons()
        if shown:
            self._selection_changed(self.list.currentItem(), None)

    def _icon(self, run: dict[str, Any]) -> QIcon | None:
        path = self._resolver(run, "thumb")
        if path is None or not path.exists():
            return None
        key = str(path)
        if key in self._icons:
            return self._icons[key]
        pix = QPixmap(str(path))
        if pix.isNull():
            return None
        icon = QIcon(pix)
        self._icons[key] = icon
        return icon

    def _tooltip(self, run: dict[str, Any]) -> str:
        lines = [run.get("label", ""), run.get("id", "")]
        params = run.get("params") or {}
        band = params.get("band")
        if band:
            lines.append(f"полоса: {float(band) / 1000:.3f} кГц")
        if run.get("legacy"):
            lines.append("старый результат из Data")
        return "\n".join(str(x) for x in lines if x)

    def select_run(self, run_id: str) -> None:
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == run_id:
                self.list.setCurrentItem(item)
                return

    def _selected_entry(self) -> dict[str, Any] | None:
        item = self.list.currentItem()
        if item is None:
            return None
        run_id = item.data(Qt.ItemDataRole.UserRole)
        return next((r for r in self._runs if r.get("id") == run_id), None)

    def _selection_changed(self, current: QListWidgetItem | None, _previous) -> None:
        entry = self._selected_entry()
        self._selected = entry
        if entry is None:
            self._update_buttons()
            return
        self.details.setHtml(self._details_html(entry))
        self.preview.setPixmap(QPixmap())
        png = self._resolver(entry, "png")
        if png is not None and png.exists():
            pix = QPixmap(str(png))
            if not pix.isNull():
                self.preview.setPixmap(pix.scaled(
                    390, 270, Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation))
            else:
                self.preview.setText("Не удалось открыть PNG")
        else:
            self.preview.setText("График для этого результата не сохранён")
        self._update_buttons()

    def _update_buttons(self) -> None:
        has = self._selected is not None
        entry = self._selected or {}
        self.btn_open.setEnabled(has)
        self.btn_png.setEnabled(has and self._resolver(entry, "png") is not None)
        self.btn_dir.setEnabled(has)
        self.btn_delete.setEnabled(has)
        readonly = bool(entry.get("readonly"))
        self.btn_delete.setText("Убрать из списка" if readonly else "Удалить")
        self.btn_dir.setText("Папка Data" if entry.get("legacy") else "Папка результата")

    # ---------- действия ----------
    def _open_selected(self) -> None:
        if self._selected:
            self.openRun.emit(self._selected.get("id", ""))

    def _open_png(self) -> None:
        if not self._selected:
            return
        path = self._resolver(self._selected, "png")
        if path is not None and path.exists():
            self.openPath.emit(str(path))

    def _open_dir(self) -> None:
        if not self._selected:
            return
        key = "phase" if self._selected.get("kind") == "demod" else "density"
        path = self._resolver(self._selected, key)
        if path is None:
            path = self._resolver(self._selected, "png")
        if path is not None:
            self.openPath.emit(str(path.parent))

    def _delete_selected(self) -> None:
        if self._selected:
            self.deleteRun.emit(self._selected.get("id", ""))

    # ---------- подробности ----------
    def _details_html(self, entry: dict[str, Any]) -> str:
        kind_name = "Демодуляция фазы" if entry.get("kind") == "demod" else "Двухцветная плотность"
        label = html.escape(str(entry.get("label") or ""))
        shot = html.escape(str(entry.get("shot") or ""))
        created = _short_date(entry.get("created"))
        params = entry.get("params") or {}
        resolved = entry.get("resolved") or {}
        summary = entry.get("summary") or {}
        rows: list[tuple[str, str]] = []
        if entry.get("kind") == "demod":
            if params.get("band") is not None:
                rows.append(("Полоса модуляции", f"{float(params['band']) / 1000:.3f} кГц"))
            if params.get("low") is not None:
                rows.append(("Нижняя граница", f"{float(params['low']):.1f} Гц"))
            if params.get("order") is not None:
                rows.append(("Порядок фильтра", str(params["order"])))
            fc_mode = params.get("fc_mode")
            specified = params.get("fc") if fc_mode == "manual" else None
            if specified:
                rows.append(("Несущая (задана)",
                             f"{float(specified) / 1e6:.6f} МГц"))
                estimate = resolved.get("fc_fine") or resolved.get("fc")
                if estimate and abs(float(estimate) - float(specified)) > 0.5:
                    rows.append(("Оценка по фазе",
                                 f"{float(estimate) / 1e6:.6f} МГц"))
            elif resolved.get("fc"):
                rows.append(("Несущая", f"{float(resolved['fc']) / 1e6:.6f} МГц"))
            if resolved.get("fs"):
                rows.append(("Частота фазы", f"{float(resolved['fs']) / 1e3:.3f} кГц"))
            if summary.get("phase_std") is not None:
                rows.append(("СКО фазы", f"{float(summary['phase_std']):.4g} рад"))
            if summary.get("amp_mod") is not None:
                rows.append(("Модуляция", f"{float(summary['amp_mod']) * 100:.2f} %"))
            crop = params.get("crop")
            if isinstance(crop, (list, tuple)) and crop and all(crop):
                rows.append(("Окно анализа", f"{float(crop[0]) * 1e3:+.3f}…{float(crop[1]) * 1e3:+.3f} мс"))
        else:
            ref_mode = {"window": "окно", "median": "медиана записи",
                        "none": "без привязки"}.get(str(params.get("ref_mode")), "—")
            rows.append(("Длины волн", f"{params.get('lambda1_nm', '—')} / {params.get('lambda2_nm', '—')} нм"))
            rows.append(("Привязка", ref_mode))
            if params.get("ref_start") is not None:
                rows.append(("Окно привязки",
                             f"{float(params['ref_start']) * 1e3:+.3f}…{float(params['ref_end']) * 1e3:+.3f} мс"))
            if "detrend" in params:
                rows.append(("Тренд",
                             "по опорному окну" if params.get("detrend") else "не снимался"))
            if summary.get("ne_std") is not None:
                rows.append(("Ne СКО", f"{float(summary['ne_std']) * 1e-17:.3f}·10^17 м^-2"))
            if summary.get("dl_std") is not None:
                rows.append(("dL СКО", f"{float(summary['dl_std']) * 1e9:.3f} нм"))
            if summary.get("ne_contrast") is not None:
                rows.append(("Контраст Ne", f"{float(summary['ne_contrast']) * 100:.1f} %"))
        if summary.get("n"):
            rows.append(("Отсчётов", str(summary["n"])))
        table = "".join(
            f"<tr><td style='color:#64748b;padding-right:10px'>{k}</td>"
            f"<td><b>{v}</b></td></tr>" for k, v in rows
        )
        files = entry.get("files") or {}
        file_lines = []
        for key, label_ in (("phase", "npz фазы"), ("density", "npz плотности"),
                            ("csv", "csv"), ("png", "png")):
            if files.get(key):
                path = self._resolver(entry, key)
                if path is not None:
                    try:
                        shown = str(path.relative_to(config.ROOT_DIR))
                    except ValueError:
                        shown = str(path)
                else:
                    shown = str(files[key])
                file_lines.append(
                    f"<tr><td style='color:#64748b'>{label_}</td>"
                    f"<td>{html.escape(shown)}</td></tr>")
        note = ""
        if entry.get("legacy"):
            note = ("<p style='color:#b45309'>Старый результат из папки Data. "
                    "Удаление убирает только карточку из списка, файлы остаются.</p>")
        return f"""
        <div style='font-family:"Segoe UI"'>
        <h2 style='margin:0 0 2px 0'>{label}</h2>
        <p style='color:#64748b;margin:0 0 8px 0'>{kind_name} · {shot} · {created}<br>
        <code>{html.escape(str(entry.get('id', '')))}</code></p>
        <table cellspacing='3'>{table}</table>
        <h3>Файлы</h3>
        <table cellspacing='3'>{''.join(file_lines)}</table>
        {note}
        <p style='color:#64748b'>Двойной щелчок по карточке открывает результат на вкладке
        «Фаза» или «Плотность». Все расчёты лежат в папке <code>Results</code>.</p>
        </div>
        """

