"""Оформление интерфейса и графиков (светлая/тёмная тема)."""

from __future__ import annotations

from pathlib import Path

import pyqtgraph as pg
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

_FONT_FAMILY: str | None = None
_CHECK_ICON = (Path(__file__).resolve().parent / "assets" / "check.svg").as_posix()


def resolve_font_family() -> str:
    """Первый доступный шрифт с кириллицей (Segoe UI в Windows, DejaVu иначе)."""
    global _FONT_FAMILY
    if _FONT_FAMILY:
        return _FONT_FAMILY
    families = set(QFontDatabase.families())
    for name in ("Segoe UI", "DejaVu Sans", "Noto Sans", "Arial"):
        if name in families:
            _FONT_FAMILY = name
            break
    else:
        app = QApplication.instance()
        _FONT_FAMILY = app.font().family() if app is not None else "Sans Serif"
    return _FONT_FAMILY

# Цвета кривых, одинаково читаемые на светлом и тёмном фоне.
BLUE = "#3b82f6"
BLUE_DARK = "#60a5fa"
CRIMSON = "#ef4444"
TEAL = "#14b8a6"
AMBER = "#f59e0b"
GRAY = "#94a3b8"
VIOLET = "#8b5cf6"

LIGHT_QSS = """
QWidget { font-family: "Segoe UI"; font-size: 9pt; color: #0f172a; }
QMainWindow, QDialog { background: #f8fafc; }
QGroupBox {
    border: 1px solid #e2e8f0; border-radius: 7px; margin-top: 15px;
    padding: 8px 8px 4px 8px; background: #ffffff;
}
QGroupBox::title {
    subcontrol-origin: margin; left: 9px; padding: 0 4px;
    color: #475569; font-weight: 600;
}
QPushButton {
    background: #ffffff; border: 1px solid #cbd5e1; border-radius: 5px;
    padding: 5px 10px;
}
QPushButton:hover { background: #f1f5f9; }
QPushButton:pressed { background: #e2e8f0; }
QPushButton:disabled { color: #94a3b8; background: #f1f5f9; border-color: #e2e8f0; }
QPushButton#primary {
    background: #2563eb; color: #ffffff; border: 1px solid #2563eb;
    font-weight: 600; padding: 6px 10px;
}
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton#primary:disabled { background: #93c5fd; border-color: #93c5fd; color: #eff6ff; }
QPushButton#danger { color: #b91c1c; border-color: #fecaca; }
QPushButton#danger:hover { background: #fef2f2; }
QCheckBox { spacing: 6px; }
QCheckBox::indicator {
    width: 14px; height: 14px;
    border: 1px solid #64748b; border-radius: 3px; background: #ffffff;
}
QCheckBox::indicator:hover { border-color: #2563eb; }
QCheckBox::indicator:checked {
    background: #2563eb; border-color: #2563eb;
    image: url("@CHECK@");
}
QCheckBox::indicator:checked:hover { background: #1d4ed8; border-color: #1d4ed8; }
QCheckBox::indicator:disabled { border-color: #cbd5e1; background: #f1f5f9; }
QCheckBox::indicator:checked:disabled { background: #93c5fd; border-color: #93c5fd; }
QToolBar { background: #ffffff; border-bottom: 1px solid #e2e8f0; spacing: 5px; padding: 5px; }
QToolBar QToolButton { padding: 5px 9px; border-radius: 5px; }
QToolBar QToolButton:hover { background: #f1f5f9; }
QToolBar QToolButton:disabled { color: #94a3b8; }
QTabWidget::pane { border: 1px solid #e2e8f0; background: #ffffff; }
QTabBar::tab {
    background: #f1f5f9; padding: 7px 15px; border: 1px solid transparent;
    border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px;
    color: #475569;
}
QTabBar::tab:selected { background: #ffffff; border-color: #e2e8f0; color: #1d4ed8; font-weight: 600; }
QTabBar::tab:hover:!selected { background: #e2e8f0; }
QTreeWidget, QListWidget, QTextBrowser, QPlainTextEdit {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 5px;
    alternate-background-color: #f8fafc;
}
QHeaderView::section {
    background: #f1f5f9; border: none; border-bottom: 1px solid #e2e8f0;
    padding: 5px; color: #475569; font-weight: 600;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #ffffff; border: 1px solid #cbd5e1; border-radius: 5px;
    padding: 3px 5px; min-height: 18px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #2563eb; }
QComboBox::drop-down { border: none; width: 18px; }
QComboBox QAbstractItemView { border: 1px solid #cbd5e1; background: #ffffff; selection-background-color: #dbeafe; }
QDockWidget { color: #475569; }
QDockWidget::title { background: #f1f5f9; padding: 6px; border-bottom: 1px solid #e2e8f0; }
QStatusBar { background: #ffffff; border-top: 1px solid #e2e8f0; }
QProgressBar {
    border: 1px solid #e2e8f0; border-radius: 5px; background: #f1f5f9;
    text-align: center; height: 15px; font-size: 8pt;
}
QProgressBar::chunk { background: #2563eb; border-radius: 4px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: #f8fafc; width: 11px; margin: 0; }
QScrollBar::handle:vertical { background: #cbd5e1; border-radius: 5px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #f8fafc; height: 11px; }
QScrollBar::handle:horizontal { background: #cbd5e1; border-radius: 5px; min-width: 24px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QMenuBar { background: #ffffff; }
QMenuBar::item:selected { background: #e2e8f0; }
QMenu { background: #ffffff; border: 1px solid #e2e8f0; }
QMenu::item:selected { background: #dbeafe; }
QSplitter::handle { background: #e2e8f0; }
QToolTip { background: #0f172a; color: #f8fafc; border: none; padding: 4px; }
QLabel#hint { color: #64748b; font-size: 8pt; }
QLabel#metrics { color: #334155; }
QLabel#badge {
    background: #f1f5f9; color: #475569; border: 1px solid #e2e8f0;
    border-radius: 9px; padding: 2px 8px; font-size: 8pt;
}
QLabel#badgeAccent {
    background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe;
    border-radius: 9px; padding: 2px 8px; font-size: 8pt;
}
"""

DARK_QSS = """
QWidget { font-family: "Segoe UI"; font-size: 9pt; color: #e2e8f0; }
QMainWindow, QDialog { background: #0b1220; }
QGroupBox {
    border: 1px solid #1e293b; border-radius: 7px; margin-top: 15px;
    padding: 8px 8px 4px 8px; background: #111827;
}
QGroupBox::title {
    subcontrol-origin: margin; left: 9px; padding: 0 4px;
    color: #94a3b8; font-weight: 600;
}
QPushButton {
    background: #1e293b; border: 1px solid #334155; border-radius: 5px;
    padding: 5px 10px; color: #e2e8f0;
}
QPushButton:hover { background: #334155; }
QPushButton:pressed { background: #475569; }
QPushButton:disabled { color: #64748b; background: #111827; border-color: #1e293b; }
QPushButton#primary {
    background: #2563eb; color: #ffffff; border: 1px solid #2563eb;
    font-weight: 600; padding: 6px 10px;
}
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton#primary:disabled { background: #1e3a8a; border-color: #1e3a8a; color: #93c5fd; }
QPushButton#danger { color: #fca5a5; border-color: #7f1d1d; }
QPushButton#danger:hover { background: #450a0a; }
QCheckBox { spacing: 6px; }
QCheckBox::indicator {
    width: 14px; height: 14px;
    border: 1px solid #64748b; border-radius: 3px; background: #0f172a;
}
QCheckBox::indicator:hover { border-color: #60a5fa; }
QCheckBox::indicator:checked {
    background: #2563eb; border-color: #2563eb;
    image: url("@CHECK@");
}
QCheckBox::indicator:checked:hover { background: #1d4ed8; border-color: #1d4ed8; }
QCheckBox::indicator:disabled { border-color: #334155; background: #111827; }
QCheckBox::indicator:checked:disabled { background: #1e3a8a; border-color: #1e3a8a; }
QToolBar { background: #0f172a; border-bottom: 1px solid #1e293b; spacing: 5px; padding: 5px; }
QToolBar QToolButton { padding: 5px 9px; border-radius: 5px; color: #e2e8f0; }
QToolBar QToolButton:hover { background: #1e293b; }
QToolBar QToolButton:disabled { color: #64748b; }
QTabWidget::pane { border: 1px solid #1e293b; background: #0f172a; }
QTabBar::tab {
    background: #111827; padding: 7px 15px; border: 1px solid transparent;
    border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px;
    color: #94a3b8;
}
QTabBar::tab:selected { background: #0f172a; border-color: #1e293b; color: #93c5fd; font-weight: 600; }
QTabBar::tab:hover:!selected { background: #1e293b; }
QTreeWidget, QListWidget, QTextBrowser, QPlainTextEdit {
    background: #0f172a; border: 1px solid #1e293b; border-radius: 5px;
    alternate-background-color: #111827; color: #e2e8f0;
}
QHeaderView::section {
    background: #111827; border: none; border-bottom: 1px solid #1e293b;
    padding: 5px; color: #94a3b8; font-weight: 600;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #0f172a; border: 1px solid #334155; border-radius: 5px;
    padding: 3px 5px; min-height: 18px; color: #e2e8f0;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #3b82f6; }
QComboBox::drop-down { border: none; width: 18px; }
QComboBox QAbstractItemView {
    border: 1px solid #334155; background: #0f172a; color: #e2e8f0;
    selection-background-color: #1d4ed8;
}
QDockWidget { color: #94a3b8; }
QDockWidget::title { background: #111827; padding: 6px; border-bottom: 1px solid #1e293b; }
QStatusBar { background: #0f172a; border-top: 1px solid #1e293b; color: #94a3b8; }
QProgressBar {
    border: 1px solid #1e293b; border-radius: 5px; background: #111827;
    text-align: center; height: 15px; font-size: 8pt; color: #e2e8f0;
}
QProgressBar::chunk { background: #3b82f6; border-radius: 4px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: #0b1220; width: 11px; margin: 0; }
QScrollBar::handle:vertical { background: #334155; border-radius: 5px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #0b1220; height: 11px; }
QScrollBar::handle:horizontal { background: #334155; border-radius: 5px; min-width: 24px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QMenuBar { background: #0f172a; color: #e2e8f0; }
QMenuBar::item:selected { background: #1e293b; }
QMenu { background: #0f172a; border: 1px solid #1e293b; color: #e2e8f0; }
QMenu::item:selected { background: #1d4ed8; }
QSplitter::handle { background: #1e293b; }
QToolTip { background: #e2e8f0; color: #0f172a; border: none; padding: 4px; }
QLabel#hint { color: #94a3b8; font-size: 8pt; }
QLabel#metrics { color: #cbd5e1; }
QLabel#badge {
    background: #111827; color: #94a3b8; border: 1px solid #1e293b;
    border-radius: 9px; padding: 2px 8px; font-size: 8pt;
}
QLabel#badgeAccent {
    background: #172554; color: #93c5fd; border: 1px solid #1e3a8a;
    border-radius: 9px; padding: 2px 8px; font-size: 8pt;
}
"""


def is_dark_mode(app: QApplication | None = None) -> bool:
    app = app or QApplication.instance()
    if app is None:
        return False
    return app.property("pmv_dark") is True


def apply_theme(app: QApplication, dark: bool) -> None:
    app.setProperty("pmv_dark", bool(dark))
    app.setStyle("Fusion")
    family = resolve_font_family()
    app.setFont(QFont(family, 9))
    if dark:
        palette = QPalette()
        roles = (
            (QPalette.ColorRole.Window, "#0b1220"),
            (QPalette.ColorRole.WindowText, "#e2e8f0"),
            (QPalette.ColorRole.Base, "#0f172a"),
            (QPalette.ColorRole.AlternateBase, "#111827"),
            (QPalette.ColorRole.Text, "#e2e8f0"),
            (QPalette.ColorRole.Button, "#1e293b"),
            (QPalette.ColorRole.ButtonText, "#e2e8f0"),
            (QPalette.ColorRole.Highlight, "#2563eb"),
            (QPalette.ColorRole.HighlightedText, "#ffffff"),
            (QPalette.ColorRole.ToolTipBase, "#e2e8f0"),
            (QPalette.ColorRole.ToolTipText, "#0f172a"),
        )
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive,
                      QPalette.ColorGroup.Disabled):
            for role, color in roles:
                palette.setColor(group, role, QColor(color))
        for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text,
                     QPalette.ColorRole.ButtonText):
            palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#64748b"))
        app.setPalette(palette)
    else:
        app.setPalette(app.style().standardPalette())
    qss = DARK_QSS if dark else LIGHT_QSS
    qss = qss.replace("@CHECK@", _CHECK_ICON).replace('"Segoe UI"', f'"{family}"')
    app.setStyleSheet(qss)
    pg.setConfigOption("background", "#0f172a" if dark else "w")
    pg.setConfigOption("foreground", "#cbd5e1" if dark else "#0f172a")


def plot_background(dark: bool) -> str:
    return "#0f172a" if dark else "w"


def plot_foreground(dark: bool) -> str:
    return "#cbd5e1" if dark else "#0f172a"


def axis_color(dark: bool) -> str:
    return "#64748b" if dark else "#94a3b8"


def text_color(dark: bool) -> str:
    return "#e2e8f0" if dark else "#0f172a"


def grid_alpha(dark: bool) -> float:
    return 0.18 if dark else 0.22


def style_plot(pw: pg.PlotWidget, dark: bool, title: str | None = None) -> None:
    pw.setBackground(plot_background(dark))
    for name in ("left", "bottom", "right", "top"):
        axis = pw.getAxis(name)
        axis.setPen(pg.mkPen(axis_color(dark)))
        axis.setTextPen(pg.mkPen(text_color(dark)))
    pw.showGrid(x=True, y=True, alpha=grid_alpha(dark))
    if title is not None:
        pw.setTitle(title, color=text_color(dark), size="10pt")


def apply_plot_font(app: QApplication) -> None:
    app.setFont(QFont(resolve_font_family(), 9))
