"""Дымовой тест интерфейса + скриншоты (offscreen, без открытия окон).

    python tests/gui_smoke.py

Нужен только PySide6/pyqtgraph; шрифты берутся из matplotlib.
"""

from __future__ import annotations

import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

FONT_DIR = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf"
if FONT_DIR.exists():
    os.environ.setdefault("QT_QPA_FONTDIR", str(FONT_DIR))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from pmview import config  # noqa: E402
from pmview.gui import theme  # noqa: E402
from pmview.gui.mainwindow import MainWindow  # noqa: E402

# в offscreen-режиме модальные окна некому закрыть
QMessageBox.exec = lambda self: 0  # type: ignore[method-assign]
QMessageBox.information = staticmethod(lambda *a, **k: 0)  # type: ignore[assignment]
QMessageBox.warning = staticmethod(lambda *a, **k: 0)  # type: ignore[assignment]
QMessageBox.critical = staticmethod(lambda *a, **k: 0)  # type: ignore[assignment]

OUT = ROOT / "screenshots"
OUT.mkdir(exist_ok=True)


def wait_idle(window: MainWindow, timeout: float = 120.0) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        app.processEvents()
        if window.worker is None and getattr(window, "scan_worker", None) is None:
            for _ in range(10):
                app.processEvents()
                time.sleep(0.01)
            if window.worker is None and getattr(window, "scan_worker", None) is None:
                return True
        time.sleep(0.02)
    return False


def shot(window: MainWindow, name: str) -> None:
    app.processEvents()
    time.sleep(0.15)
    app.processEvents()
    window.grab().save(str(OUT / name))
    print("screenshot", name)


app = QApplication([])
theme.apply_theme(app, False)
window = MainWindow(config.load_settings())
window.resize(1600, 1000)
window.show()
ok = wait_idle(window)
print("idle:", ok, "records:", len(window.records), "runs:", len(window.store.load()))
if window.current_info is None:
    raise SystemExit("не удалось загрузить запись")

window.tabs.setCurrentWidget(window.signal_view)
shot(window, "01_signal.png")

runs = window.store.load()
c1 = next((r for r in runs if r.get("kind") == "demod" and r.get("channel") == "C1"), None)
density = next((r for r in runs if r.get("kind") == "density"), None)
if c1 is None:
    raise SystemExit("нет расчёта C1 — сначала выполните demod")
window.show_run(c1["id"])
shot(window, "02_phase.png")

if density is not None:
    window.show_run(density["id"])
    shot(window, "03_density.png")

window.tabs.setCurrentWidget(window.results_view)
window.results_view.select_run((density or c1)["id"])
shot(window, "04_results.png")

window.close()
app.processEvents()
print("готово")
