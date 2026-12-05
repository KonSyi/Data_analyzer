"""Дымовой GUI-тест параллельного пакета на синтетических данных.

    python tests/gui_batch_smoke.py

Не нужны реальные записи. Сценарий:
1. создать во временной папке 3 записи .npy;
2. открыть окно (offscreen), дождаться фонового сканирования и загрузки записи;
3. запустить «Демодуляцию всех» в 2 процесса, дождаться 3 результатов;
4. дописать в папку новый файл — окно должно обновить список само;
5. запустить «Только новые» — должен посчитаться ровно один новый файл.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

FS = 2.5e9
N = 1_000_000
FC = 100e6


def write_record(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    t0 = -1e-4
    t = t0 + np.arange(N, dtype=np.float64) / FS
    phase = 0.02 * np.sin(2 * np.pi * 700 * t) + 1e-3 * rng.standard_normal(N)
    x = 0.1 * np.cos(2 * np.pi * FC * t + phase)
    data = np.empty((N, 2), dtype=np.float32)
    data[:, 0] = t.astype(np.float32)
    data[:, 1] = x.astype(np.float32)
    np.save(path, data)


def csv_header(expected: int) -> str:
    return ("LECROYWR640Zi,60762,Waveform\n"
            f"Segments,1,SegmentSize,{expected}\n"
            "Segment,TrigTime,TimeSinceSegment1\n"
            "#1,03-Dec-2026 16:46:11,0\n"
            "Time,Ampl\n")


def csv_lines(start: int, count: int) -> str:
    t = -1e-4 + np.arange(start, start + count) / FS
    x = 0.1 * np.cos(2 * np.pi * FC * t)
    return "".join(f"{tt:.10g},{xx:.9g}\n" for tt, xx in zip(t, x))


def wait_until(app, predicate, timeout: float = 120.0) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    return False


def main() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import matplotlib

    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    if font_dir.exists():
        os.environ.setdefault("QT_QPA_FONTDIR", str(font_dir))

    from PySide6.QtWidgets import QApplication, QMessageBox

    # в offscreen-режиме модальные окна некому закрыть
    QMessageBox.exec = lambda self: 0  # type: ignore[method-assign]
    QMessageBox.information = staticmethod(lambda *a, **k: 0)  # type: ignore[assignment]
    QMessageBox.warning = staticmethod(lambda *a, **k: 0)  # type: ignore[assignment]
    QMessageBox.critical = staticmethod(lambda *a, **k: 0)  # type: ignore[assignment]

    from pmview import config
    from pmview.gui import theme
    from pmview.gui.mainwindow import MainWindow

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        data_dir = root / "Data"
        data_dir.mkdir()
        write_record(data_dir / "C1_shot0.npy", seed=0)
        write_record(data_dir / "C3_shot0.npy", seed=1)
        write_record(data_dir / "C1_shot1.npy", seed=2)

        app = QApplication([])
        theme.apply_theme(app, False)
        settings = dict(config.DEFAULT_SETTINGS)
        settings.update({
            "data_dir": str(data_dir),
            "cache_dir": str(root / "cache"),
            "results_dir": str(root / "Results"),
            "workers": 2,
            "legacy_imported": True,
        })
        window = MainWindow(settings)
        window.resize(1500, 950)
        window.show()

        def idle() -> bool:
            return window.scan_worker is None and window.worker is None

        ok = wait_until(app, lambda: idle() and len(window.records) == 3)
        print(f"1. сканирование: {ok}, записей: {len(window.records)}")
        ok = ok and wait_until(app, lambda: idle() and window.current_info is not None)
        print(f"2. первая запись загружена: {ok}, "
              f"текущая: {getattr(window.current_info, 'stem', None)}")

        window.params_panel.set_batch_workers(2)
        window.run_demod_all()
        ok_batch = wait_until(app, lambda: idle() and len(window.store.load()) == 3)
        print(f"3. пакет в 2 процесса: {ok_batch}, результатов: {len(window.store.load())}")

        write_record(data_dir / "C3_shot_new.npy", seed=42)
        appeared = wait_until(app, lambda: len(window.records) == 4, timeout=60.0)
        print(f"4. новый файл подхвачен сам: {appeared}, записей: {len(window.records)}")

        window.run_demod_new()
        ok_new = wait_until(app, lambda: idle() and len(window.store.load()) == 4)
        print(f"5. «Только новые»: {ok_new}, результатов: {len(window.store.load())}")

        # 6. медленно дописываемый CSV должен появиться и «устояться» сам,
        #    без ручного обновления списка
        live = data_dir / "C3_live.csv"
        with live.open("w", encoding="utf-8") as fh:
            fh.write(csv_header(600_000))
            fh.write(csv_lines(0, 300_000))
        got = wait_until(app, lambda: len(window.records) == 5, timeout=30.0)
        for start in range(300_000, 600_000, 60_000):
            with live.open("a", encoding="utf-8") as fh:
                fh.write(csv_lines(start, 60_000))
            app.processEvents()
            time.sleep(0.4)

        def live_info():
            return next((r for r in window.records if r.stem == "C3_live"), None)

        settled = wait_until(
            app, lambda: live_info() is not None and not live_info().writing,
            timeout=45.0)
        print(f"6. дописываемый CSV устоялся без F5: {got and settled}")
        window.run_demod_new()
        ok_live = wait_until(app, lambda: idle() and len(window.store.load()) == 5)
        print(f"7. новый CSV посчитан: {ok_live}, "
              f"результатов: {len(window.store.load())}")

        # тест не должен трогать настоящий settings.json пользователя
        with mock.patch.object(config, "save_settings"):
            window.close()
            # окно держит memmap сигнала — освобождаем, иначе временную папку
            # на Windows нельзя удалить
            window.current_x = None
            window.current_info = None
            app.processEvents()
        success = bool(ok and ok_batch and appeared and ok_new
                       and got and settled and ok_live)
        print("ИТОГ:", "ok" if success else "FAIL")
        return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
