"""Дымовой GUI-тест: несущая «вручную» доходит до результата.

    python tests/gui_manual_carrier_smoke.py

Проверяет два бага блока «Демодуляция (фаза)»:
1. после расчёта поле несущей «сбрасывалось» на автооценку;
2. в результат (карточку, вкладку «Фаза», журнал) записывалась уточнённая
   расчётом несущая, а не заданная, из-за чего казалось, что расчёт всегда
   берёт рассчитанную несущую.

Тест на синтетических записях (offscreen) проверяет, что:

1. в авторежиме поле и результат по-прежнему показывают уточнённую несущую;
2. после «Рассчитать фазу» в ручном режиме остаётся введённое значение,
   расчёт использует его, и оно же записывается в результат (params.fc и
   resolved.fc), а уточнённая по фазе оценка хранится отдельно
   (resolved.fc_fine) и показывается в карточке результата;
3. в ручном режиме введённое значение сохраняется и в настройках;
4. переключение на «авто» снова показывает автооценку, а после пакетного
   расчёта («Все записи») ручное значение не меняется;
5. переключение записи не трогает ручное значение.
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

FS = 2.5e9
N = 1_000_000
FC = 100e6
#: шаг поля несущей: 6 знаков после запятой в МГц, то есть 1 Гц
FC_STEP_MHZ = 1e-6


def write_record(path: Path, seed: int = 0) -> None:
    import numpy as np

    rng = np.random.default_rng(seed)
    t0 = -1e-4
    t = t0 + np.arange(N, dtype=np.float64) / FS
    phase = 0.02 * np.sin(2 * np.pi * 700 * t) + 1e-3 * rng.standard_normal(N)
    x = 0.1 * np.cos(2 * np.pi * FC * t + phase)
    data = np.empty((N, 2), dtype=np.float32)
    data[:, 0] = t.astype(np.float32)
    data[:, 1] = x.astype(np.float32)
    np.save(path, data)


def wait_until(app, predicate, timeout: float = 180.0) -> bool:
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

    checks: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append(bool(ok))
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" — {detail}" if detail else ""))

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        data_dir = root / "Data"
        data_dir.mkdir()
        write_record(data_dir / "C1_shot0.npy", seed=0)
        write_record(data_dir / "C3_shot1.npy", seed=1)

        app = QApplication([])
        theme.apply_theme(app, False)
        settings = dict(config.DEFAULT_SETTINGS)
        settings.update({
            "data_dir": str(data_dir),
            "cache_dir": str(root / "cache"),
            "results_dir": str(root / "Results"),
            "workers": 1,
            "legacy_imported": True,
        })
        window = MainWindow(settings)
        window.resize(1500, 950)
        window.show()
        panel = window.params_panel

        def idle() -> bool:
            return window.scan_worker is None and window.worker is None

        loaded = wait_until(app, lambda: idle() and len(window.records) == 2
                            and window.current_info is not None)
        if not loaded:
            print("FAIL не удалось загрузить синтетические записи")
            return 1
        first = window.current_info

        def manual_mode(value_mhz: float) -> None:
            panel.fc_mode.setCurrentIndex(panel.fc_mode.findData("manual"))
            panel.fc_spin.setValue(value_mhz)

        def auto_mode() -> None:
            panel.fc_mode.setCurrentIndex(panel.fc_mode.findData("auto"))

        def last_entry():
            entry_id = window._phase_entry_id
            return window.store.get(entry_id) if entry_id else None

        # 1. авторежим: после расчёта поле показывает уточнённую несущую
        auto_before = panel.fc_spin.value()
        window.run_demod()
        if not wait_until(app, lambda: idle() and last_entry() is not None):
            print("FAIL одиночный расчёт не завершился")
            return 1
        entry_auto = last_entry()
        resolved_auto = float((entry_auto.get("resolved") or {})["fc"]) / 1e6
        check("авто: режим остался авто", panel.fc_mode.currentData() == "auto")
        check("авто: поле обновилось уточнённой несущей",
              abs(panel.fc_spin.value() - resolved_auto) <= FC_STEP_MHZ * 1.5,
              f"поле {panel.fc_spin.value():.6f} МГц, уточнённая {resolved_auto:.6f} МГц")
        check("авто: несущая результата — уточнённая оценка",
              abs(resolved_auto
                  - float((entry_auto.get("resolved") or {})["fc_fine"]) / 1e6)
              <= FC_STEP_MHZ * 1.5,
              f"resolved.fc={resolved_auto:.6f} МГц")
        check("авто: уточнённая несущая отличается от оценки по спектру",
              abs(resolved_auto - auto_before) > FC_STEP_MHZ,
              f"было {auto_before:.6f} МГц")

        # 2. ручной режим: значение выживает расчёт и попадает в результат
        manual_mode(100.5)
        params = panel.demod_params()
        check("вручную: параметры расчёта берут введённое значение",
              params.fc_mode == "manual" and params.fc == 100.5e6,
              f"fc={params.fc!r}")
        check("вручную: подпись источника показывает заданную несущую",
              "100.500000" in panel.source_label.text()
              and "вручную" in panel.source_label.text(),
              panel.source_label.text().split("<br>")[-1])
        window.run_demod()
        if not wait_until(app, lambda: idle() and last_entry() is not None
                          and last_entry().get("id") != entry_auto.get("id")):
            print("FAIL расчёт с ручной несущей не завершился")
            return 1
        entry_manual = last_entry()
        manual_resolved = entry_manual.get("resolved") or {}
        estimate_manual = float(manual_resolved["fc_fine"]) / 1e6
        check("вручную: расчёт использовал введённое значение",
              abs(float(entry_manual["params"]["fc"]) - 100.5e6) < 1.0,
              f"params.fc={entry_manual['params']['fc'] / 1e6:.6f} МГц")
        check("вручную: в результате записана заданная несущая",
              abs(float(manual_resolved["fc"]) - 100.5e6) < 1.0,
              f"resolved.fc={float(manual_resolved['fc']) / 1e6:.6f} МГц")
        check("вручную: уточнённая оценка сохранена отдельно",
              abs(float(manual_resolved["fc_fine"]) - 100.5e6) > 1e3
              and abs(estimate_manual - resolved_auto) < 1.0,
              f"resolved.fc_fine={estimate_manual:.6f} МГц")
        data_manual = window.store.load_phase(entry_manual)
        check("вручную: загрузка результата отдаёт заданную несущую",
              abs(float(data_manual["fc"]) / 1e6 - 100.5) <= FC_STEP_MHZ
              and abs(float(data_manual["fc_estimate"]) / 1e6 - estimate_manual)
              <= FC_STEP_MHZ * 1.5,
              f"fc={float(data_manual['fc']) / 1e6:.6f} МГц, "
              f"оценка={float(data_manual['fc_estimate']) / 1e6:.6f} МГц")
        check("вручную: на вкладке «Фаза» несущая — заданная",
              abs(float(window.phase_view._data["fc"]) / 1e6 - 100.5) <= FC_STEP_MHZ,
              f"f0={float(window.phase_view._data['fc']) / 1e6:.6f} МГц")
        details = window.results_view._details_html(entry_manual)
        check("вручную: в карточке результата заданная несущая и оценка по фазе",
              "Несущая (задана)" in details and "Оценка по фазе" in details
              and "100.500000" in details,
              "разделы карточки на месте")
        check("вручную: поле не сброшено после расчёта",
              panel.fc_mode.currentData() == "manual"
              and abs(panel.fc_spin.value() - 100.5) <= FC_STEP_MHZ,
              f"поле {panel.fc_spin.value():.6f} МГц")

        # 3. ручное значение сохраняется в настройках (иначе после перезапуска
        #    поле вернулось бы к автооценке)
        saved: dict = {}
        with mock.patch.object(config, "save_settings",
                               side_effect=lambda data, *a, **k: saved.update(data)):
            window._save_settings()
        saved_demod = saved.get("demod") or {}
        check("вручную: значение попадает в сохранённые настройки",
              saved_demod.get("fc_mode") == "manual"
              and abs(float(saved_demod.get("fc") or 0.0) - 100.5e6) < 1.0,
              f"settings.demod.fc={saved_demod.get('fc')!r}")

        # 4. переключение на «авто» снова показывает автооценку расчёта
        auto_mode()
        check("авто: поле снова показывает автооценку",
              abs(panel.fc_spin.value() - estimate_manual) <= FC_STEP_MHZ * 1.5,
              f"поле {panel.fc_spin.value():.6f} МГц, оценка {estimate_manual:.6f} МГц")
        check("авто: подпись источника без пометки «вручную»",
              "вручную" not in panel.source_label.text()
              and f"{estimate_manual:.6f}" in panel.source_label.text(),
              panel.source_label.text().split("<br>")[-1])

        # 5. ручной режим: значение выживает пакетный расчёт («Все записи»)
        manual_mode(100.25)
        before_ids = {r.get("id") for r in window.store.load()}
        window.run_demod_all()
        done = wait_until(
            app, lambda: idle() and len({r.get("id") for r in window.store.load()}
                                        - before_ids) == len(window.records))
        new_runs = [r for r in window.store.load() if r.get("id") not in before_ids]
        check("вручную: пакет посчитал все записи", done and len(new_runs) == 2,
              f"новых результатов: {len(new_runs)}")
        check("вручную: пакет использовал введённое значение",
              all(abs(float((r.get("params") or {}).get("fc") or 0.0) - 100.25e6) < 1.0
                  for r in new_runs),
              ", ".join(f"{(r.get('params') or {}).get('fc')}" for r in new_runs))
        check("вручную: в результатах пакета заданная несущая",
              all(abs(float((r.get("resolved") or {}).get("fc") or 0.0) - 100.25e6) < 1.0
                  for r in new_runs),
              ", ".join(f"{(r.get('resolved') or {}).get('fc')}" for r in new_runs))
        check("вручную: поле не сброшено после пакета",
              panel.fc_mode.currentData() == "manual"
              and abs(panel.fc_spin.value() - 100.25) <= FC_STEP_MHZ,
              f"поле {panel.fc_spin.value():.6f} МГц")

        # 6. переключение записи не трогает ручное значение
        manual_mode(100.75)
        other = next(r for r in window.records if r.stem != first.stem)
        window.on_record_selected(other)
        switched = wait_until(
            app, lambda: idle() and window.current_info is not None
            and window.current_info.path == other.path)
        check("вручную: переключение записи сохраняет значение",
              switched and panel.fc_mode.currentData() == "manual"
              and abs(panel.fc_spin.value() - 100.75) <= FC_STEP_MHZ,
              f"поле {panel.fc_spin.value():.6f} МГц")
        check("вручную: подпись источника для новой записи — заданная несущая",
              "100.750000" in panel.source_label.text()
              and "вручную" in panel.source_label.text(),
              panel.source_label.text().split("<br>")[-1])

        # тест не должен трогать настоящий settings.json пользователя
        with mock.patch.object(config, "save_settings"):
            window.close()
            # окно держит memmap сигнала — освобождаем, иначе временную папку
            # на Windows нельзя удалить
            window.current_x = None
            window.current_info = None
            app.processEvents()

    success = all(checks)
    print(f"ИТОГ: {'ok' if success else 'FAIL'} ({sum(checks)}/{len(checks)})")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
