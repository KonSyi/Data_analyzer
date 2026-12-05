"""Фоновый поток для тяжёлых операций и интерфейс списка записей."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QPushButton,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .. import rawdata


def _fmt_fc(fc: float | None) -> str:
    return f"{fc / 1e6:.6f}" if fc else "—"


class DataPanel(QWidget):
    recordSelected = Signal(object)
    prepareAllRequested = Signal()
    refreshRequested = Signal()
    openFolderRequested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Фильтр по имени записи…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._apply_filter)
        layout.addWidget(self.search)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Запись", "f₀, МГц", "Кэш"])
        self.tree.setAlternatingRowColors(True)
        self.tree.setRootIsDecorated(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QTreeWidget.SelectionMode.SingleSelection)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        self.tree.currentItemChanged.connect(self._current_changed)
        header = self.tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.tree, 1)

        row = QHBoxLayout()
        self.btn_prepare = QPushButton("Подготовить все")
        self.btn_prepare.setToolTip("Прочитать файлы и построить кэш (быстро открывается потом)")
        self.btn_prepare.clicked.connect(self.prepareAllRequested)
        self.btn_refresh = QPushButton("Обновить")
        self.btn_refresh.clicked.connect(self.refreshRequested)
        row.addWidget(self.btn_prepare)
        row.addWidget(self.btn_refresh)
        layout.addLayout(row)

        self.summary = QLabel("")
        self.summary.setObjectName("hint")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self._records: list[rawdata.RecordInfo] = []
        self._by_path: dict[str, QTreeWidgetItem] = {}

    # ---------- наполнение ----------
    def set_records(self, records: list[rawdata.RecordInfo], current_path: str | None = None) -> None:
        self._records = list(records)
        self.tree.blockSignals(True)
        expanded = {self.tree.topLevelItem(i).text(0)
                    for i in range(self.tree.topLevelItemCount())
                    if self.tree.topLevelItem(i).isExpanded()}
        self.tree.clear()
        self._by_path.clear()
        groups: dict[str, QTreeWidgetItem] = {}
        for info in records:
            group_key = info.shot or "Без имени"
            parent = groups.get(group_key)
            if parent is None:
                parent = QTreeWidgetItem([group_key, "", ""])
                self.tree.addTopLevelItem(parent)
                parent.setFirstColumnSpanned(True)
                font = parent.font(0)
                font.setBold(True)
                parent.setFont(0, font)
                parent.setForeground(0, QColor("#475569"))
                parent.setFlags(parent.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                groups[group_key] = parent
            channel = info.channel or info.stem
            if info.cached:
                cached = "✓"
            elif info.writing:
                cached = "…"
            else:
                cached = "—"
            child = QTreeWidgetItem([channel, _fmt_fc(info.fc), cached])
            # в колонке f₀ показываем несущую из кэша превью, если она уже известна
            if info.error:
                child.setToolTip(0, f"{info.path}\nошибка: {info.error}")
                child.setForeground(0, QColor("#b91c1c"))
            elif info.writing:
                child.setToolTip(0, f"{info.path}\nфайл ещё дописывается — "
                                    "дождитесь завершения записи")
            else:
                child.setToolTip(0, info.path)
            child.setData(0, Qt.ItemDataRole.UserRole, info)
            color = "#059669" if info.cached else ("#d97706" if info.writing else "#94a3b8")
            child.setForeground(2, QColor(color))
            parent.addChild(child)
            self._by_path[str(Path(info.path))] = child
        self.tree.blockSignals(False)
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            item.setExpanded(True if not expanded else item.text(0) in expanded)
        cached_n = sum(1 for r in records if r.cached)
        writing_n = sum(1 for r in records if r.writing)
        summary = f"Записей: {len(records)}, в кэше: {cached_n}."
        if writing_n:
            summary += f" Ещё пишутся: {writing_n}."
        summary += " Выберите запись, чтобы посмотреть сигнал и спектр."
        self.summary.setText(summary)
        if current_path:
            self.select_record(current_path)
        if self.tree.currentItem() is None and records:
            self._select_first()

    def _select_first(self) -> None:
        fallback: QTreeWidgetItem | None = None
        for i in range(self.tree.topLevelItemCount()):
            parent = self.tree.topLevelItem(i)
            for j in range(parent.childCount()):
                child = parent.child(j)
                if fallback is None:
                    fallback = child
                info = child.data(0, Qt.ItemDataRole.UserRole)
                if isinstance(info, rawdata.RecordInfo) and \
                        not info.error and not info.writing:
                    self.tree.setCurrentItem(child)
                    return
        if fallback is not None:
            self.tree.setCurrentItem(fallback)

    def select_first(self) -> None:
        """Выбрать первую запись (например, после первичного сканирования)."""
        self._select_first()

    def select_record(self, path: str) -> None:
        key = str(Path(path))
        item = self._by_path.get(key)
        if item is not None:
            self.tree.setCurrentItem(item)
            self.tree.scrollToItem(item)

    def update_record(self, info: rawdata.RecordInfo) -> None:
        item = self._by_path.get(str(Path(info.path)))
        if item is None:
            return
        item.setText(1, _fmt_fc(info.fc))
        if info.cached:
            item.setText(2, "✓")
        elif info.writing:
            item.setText(2, "…")
        else:
            item.setText(2, "—")
        color = "#059669" if info.cached else ("#d97706" if info.writing else "#94a3b8")
        item.setForeground(2, QColor(color))
        item.setData(0, Qt.ItemDataRole.UserRole, info)

    def set_enabled(self, enabled: bool) -> None:
        self.tree.setEnabled(enabled)
        self.btn_prepare.setEnabled(enabled)
        self.btn_refresh.setEnabled(enabled)
        self.search.setEnabled(enabled)

    # ---------- фильтр и события ----------
    def _apply_filter(self, text: str) -> None:
        text = text.strip().lower()
        for i in range(self.tree.topLevelItemCount()):
            parent = self.tree.topLevelItem(i)
            visible = 0
            for j in range(parent.childCount()):
                child = parent.child(j)
                match = not text or text in child.text(0).lower() or text in parent.text(0).lower()
                child.setHidden(not match)
                visible += int(match)
            parent.setHidden(visible == 0)

    def _current_changed(self, current: QTreeWidgetItem | None, _previous) -> None:
        if current is None:
            return
        info = current.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(info, rawdata.RecordInfo):
            self.recordSelected.emit(info)

    def _context_menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        if item is None:
            return
        info = item.data(0, Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        act_open = menu.addAction("Показать сигнал")
        act_folder = menu.addAction("Показать в проводнике")
        menu.addSeparator()
        act_refresh = menu.addAction("Обновить список")
        chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
        if chosen is act_open and isinstance(info, rawdata.RecordInfo):
            self.recordSelected.emit(info)
        elif chosen is act_folder and isinstance(info, rawdata.RecordInfo):
            self.openFolderRequested.emit(str(Path(info.path).parent))
        elif chosen is act_refresh:
            self.refreshRequested.emit()
