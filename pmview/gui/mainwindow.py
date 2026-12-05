"""Главное окно PMViewer."""

from __future__ import annotations

import html
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import (
    QByteArray, QFileSystemWatcher, QTimer, Qt, QUrl,
)
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QDockWidget, QFileDialog, QLabel, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QStyle, QTabWidget,
    QToolBar, QVBoxLayout, QWidget,
)

from .. import batch, config, rawdata, store, tasks
from . import density_view, phase_view, results_view, signal_view, theme
from .data_panel import DataPanel
from .params_panel import ParamsPanel
from .results_view import ResultsView
from .worker import Worker


class MainWindow(QMainWindow):
    def __init__(self, settings: dict[str, Any] | None = None, parent=None):
        super().__init__(parent)
        self.settings = settings if settings is not None else config.load_settings()
        self.data_dir = Path(self.settings.get("data_dir") or config.DATA_DIR)
        self.cache_dir = Path(self.settings.get("cache_dir") or config.CACHE_DIR)
        self.results_dir = Path(self.settings.get("results_dir") or config.RESULTS_DIR)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.store = store.ResultsStore(self.results_dir)
        self.records: list[rawdata.RecordInfo] = []
        self.current_info: rawdata.RecordInfo | None = None
        self.current_preview: dict[str, Any] | None = None
        self.current_x = None
        self.worker: Worker | None = None
        self.scan_worker: Worker | None = None
        self._pending_scan = False
        self._initial_select = False
        self._job_on_done: Callable[[Any], None] | None = None
        self._job_failed = False
        self._phase_entry_id: str | None = None
        self._density_entry_id: str | None = None
        self._syncing_ref = False
        self._busy = False

        # Появление новых файлов в папке данных: изменение каталога запускает
        # фоновое сканирование, не блокируя интерфейс.
        self._scan_timer = QTimer(self)
        self._scan_timer.setSingleShot(True)
        self._scan_timer.setInterval(1500)
        self._scan_timer.timeout.connect(self._request_scan)
        self._watcher: QFileSystemWatcher | None = None
        # Пока в папке есть только что изменённые/дописывающиеся файлы,
        # повторяем сканирование: на Windows события об append ненадёжны.
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(3000)
        self._settle_timer.timeout.connect(self._request_scan)
        self._settle_attempts = 0
        self._settle_limit = 25

        self.setWindowTitle(config.APP_TITLE)
        self.resize(1520, 960)
        self.setMinimumSize(1280, 720)
        self.setDockOptions(QMainWindow.DockOption.AnimatedDocks
                            | QMainWindow.DockOption.AllowNestedDocks
                            | QMainWindow.DockOption.AllowTabbedDocks)
        self._build_ui()
        self._make_actions()
        self._restore_settings()
        self._setup_watcher()
        self.log(f"{config.APP_NAME} {config.APP_VERSION}: данные {self.data_dir}")
        self._refresh_results(initial=True)
        self._scan_data(initial=True)

    # ==================== интерфейс ====================
    def _build_ui(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.signal_view = signal_view.SignalView()
        self.phase_view = phase_view.PhaseView()
        self.density_view = density_view.DensityView()
        self.results_view = ResultsView(self.store.resolve_file)
        self.tabs.addTab(self.signal_view, "Сигнал и спектр")
        self.tabs.addTab(self.phase_view, "Фаза")
        self.tabs.addTab(self.density_view, "Плотность")
        self.tabs.addTab(self.results_view, "Результаты")
        self.setCentralWidget(self.tabs)

        self.data_panel = DataPanel()
        self.left_dock = QDockWidget("Записи", self)
        self.left_dock.setObjectName("dock_records")
        self.left_dock.setWidget(self.data_panel)
        self.left_dock.setMinimumWidth(310)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.left_dock)

        self.params_panel = ParamsPanel()
        self.right_dock = QDockWidget("Параметры расчёта", self)
        self.right_dock.setObjectName("dock_params")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.params_panel)
        self.right_dock.setWidget(scroll)
        self.right_dock.setMinimumWidth(440)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.right_dock)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        self.log_dock = QDockWidget("Журнал", self)
        self.log_dock.setObjectName("dock_log")
        self.log_dock.setWidget(self.log_view)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)
        self.log_dock.setMinimumHeight(90)

        status = self.statusBar()
        self.status_label = QLabel("Готово")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(220)
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        self.btn_cancel = QPushButton("Остановить")
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self.cancel_job)
        status.addWidget(self.status_label, 1)
        status.addPermanentWidget(self.progress)
        status.addPermanentWidget(self.btn_cancel)

        self.data_panel.recordSelected.connect(self.on_record_selected)
        self.data_panel.prepareAllRequested.connect(self.prepare_all)
        self.data_panel.refreshRequested.connect(lambda: self._scan_data())
        self.data_panel.openFolderRequested.connect(self.open_path)
        self.params_panel.demodRequested.connect(self.run_demod)
        self.params_panel.demodAllRequested.connect(self.run_demod_all)
        self.params_panel.demodNewRequested.connect(self.run_demod_new)
        self.params_panel.densityRequested.connect(self.run_density)
        self.params_panel.pairChanged.connect(self.on_pair_changed)
        self.params_panel.refWindowChanged.connect(self.on_ref_changed)
        self.params_panel.cropFromSelectionRequested.connect(self.crop_from_selection)
        self.params_panel.refFromSelectionRequested.connect(self.ref_from_selection)
        self.density_view.regionChanged.connect(self.on_density_region)
        self.density_view.runRequested.connect(self.run_density)
        self.phase_view.compareRequested.connect(self.on_compare)
        self.results_view.openRun.connect(self.show_run)
        self.results_view.deleteRun.connect(self.delete_run)
        self.results_view.openPath.connect(self.open_path)
        self.results_view.importLegacyRequested.connect(self.import_legacy)
        self.results_view.refreshRequested.connect(lambda: self._refresh_results())

    def _action(self, text: str, slot, shortcut: str | None = None,
                icon: QStyle.StandardPixmap | None = None,
                tip: str | None = None) -> QAction:
        act = QAction(text, self)
        act.triggered.connect(slot)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
        if icon is not None:
            act.setIcon(self.style().standardIcon(icon))
        if tip:
            act.setToolTip(tip)
            act.setStatusTip(tip)
        return act

    def _make_actions(self) -> None:
        self.act_open = self._action("Открыть папку данных…", self.open_data_folder,
                                     "Ctrl+O", QStyle.StandardPixmap.SP_DirOpenIcon,
                                     "Выбрать папку с записями")
        self.act_refresh = self._action("Обновить список", lambda: self._scan_data(),
                                        "F5", QStyle.StandardPixmap.SP_BrowserReload,
                                        "Перечитать папку Data")
        self.act_prepare = self._action("Подготовить кэш", self.prepare_all,
                                        None, QStyle.StandardPixmap.SP_DialogSaveButton,
                                        "Прочитать все записи и сохранить быстрый кэш")
        self.act_demod = self._action("Демодуляция", self.run_demod, "F6",
                                      QStyle.StandardPixmap.SP_MediaPlay,
                                      "Рассчитать фазу текущей записи")
        self.act_demod_all = self._action("Демодуляция всех", self.run_demod_all,
                                          "Shift+F6", None,
                                          "Рассчитать фазу всех записей")
        self.act_demod_new = self._action("Демодуляция только новых", self.run_demod_new,
                                          None, None,
                                          "Рассчитать фазу записей, для которых ещё нет результата")
        self.act_density = self._action("Плотность", self.run_density, "F7",
                                        QStyle.StandardPixmap.SP_ComputerIcon,
                                        "Двухцветная интерферометрия по выбранной паре")
        self.act_stop = self._action("Остановить", self.cancel_job, "Ctrl+.",
                                     QStyle.StandardPixmap.SP_MediaStop,
                                     "Прервать текущий расчёт")
        self.act_stop.setEnabled(False)
        self.act_results = self._action("Результаты", lambda: self.tabs.setCurrentWidget(self.results_view),
                                        "Ctrl+R", QStyle.StandardPixmap.SP_FileDialogListView,
                                        "Открыть галерею результатов")
        self.act_import = self._action("Импорт старых результатов",
                                       self.import_legacy, None, None,
                                       "Добавить *.phase.npz и *_density.npz из Data")
        self.act_open_results = self._action("Открыть папку Results",
                                             lambda: self.open_path(str(self.results_dir)))
        self.act_quit = self._action("Выход", self.close, "Ctrl+Q")
        self.act_theme = QAction("Тёмная тема", self)
        self.act_theme.setCheckable(True)
        self.act_theme.toggled.connect(self._toggle_theme)
        self.act_log = QAction("Журнал", self)
        self.act_log.setCheckable(True)
        self.act_log.setChecked(True)
        self.act_log.toggled.connect(self.log_dock.setVisible)
        self.act_reset_layout = self._action("Сбросить расположение панелей",
                                             self._reset_layout)
        self.act_readme = self._action("Открыть README", self.open_readme)
        self.act_about = self._action("О программе", self.about)

        menubar = self.menuBar()
        file_menu = menubar.addMenu("Файл")
        file_menu.addAction(self.act_open)
        file_menu.addAction(self.act_refresh)
        file_menu.addSeparator()
        file_menu.addAction(self.act_import)
        file_menu.addAction(self.act_open_results)
        file_menu.addSeparator()
        file_menu.addAction(self.act_quit)

        calc_menu = menubar.addMenu("Расчёт")
        calc_menu.addAction(self.act_demod)
        calc_menu.addAction(self.act_demod_all)
        calc_menu.addAction(self.act_demod_new)
        calc_menu.addAction(self.act_density)
        calc_menu.addSeparator()
        calc_menu.addAction(self.act_stop)

        view_menu = menubar.addMenu("Вид")
        view_menu.addAction(self.act_theme)
        view_menu.addAction(self.act_log)
        view_menu.addSeparator()
        view_menu.addAction(self.act_reset_layout)

        help_menu = menubar.addMenu("Справка")
        help_menu.addAction(self.act_readme)
        help_menu.addAction(self.act_about)

        toolbar = QToolBar("Основное")
        toolbar.setObjectName("main_toolbar")
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.addAction(self.act_open)
        toolbar.addAction(self.act_refresh)
        toolbar.addAction(self.act_prepare)
        toolbar.addSeparator()
        toolbar.addAction(self.act_demod)
        toolbar.addAction(self.act_demod_all)
        toolbar.addAction(self.act_demod_new)
        toolbar.addAction(self.act_density)
        toolbar.addSeparator()
        toolbar.addAction(self.act_stop)
        toolbar.addSeparator()
        toolbar.addAction(self.act_results)
        self.addToolBar(toolbar)
        self.toolbar = toolbar

    # ==================== данные ====================
    def _scan_data(self, initial: bool = False) -> None:
        """Перечитать папку данных в фоне, не блокируя интерфейс."""
        if initial:
            self._initial_select = True
        self._request_scan()

    def _request_scan(self) -> None:
        if self.scan_worker is not None:
            self._pending_scan = True
            return
        self._start_scan()

    def _start_scan(self) -> None:
        worker = Worker(tasks.scan_records, self.data_dir, self.cache_dir)
        self.scan_worker = worker
        worker.progress.connect(self._on_scan_progress)
        worker.finished_ok.connect(self._on_scan_done)
        worker.failed.connect(self._on_scan_failed)
        worker.finished.connect(self._on_scan_finished)
        worker.start()

    def _on_scan_progress(self, _percent: int, message: str) -> None:
        # не перебиваем сообщения основного расчёта, если он идёт
        if self.worker is None:
            self.status_label.setText(message)

    def _on_scan_done(self, records: list[rawdata.RecordInfo]) -> None:
        old_paths = {str(Path(r.path)) for r in self.records}
        known_paths = {str(Path(r.path)) for r in records}
        appeared = [r for r in records if str(Path(r.path)) not in old_paths]
        # Рост файла между двумя сканами — он ещё пишется, даже если probe
        # не успел поймать изменение размера за время чтения заголовка.
        old_stats = {str(Path(r.path)): (r.source_size, r.source_mtime)
                     for r in self.records}
        for info in records:
            if info.error:
                continue
            prev = old_stats.get(str(Path(info.path)))
            if prev is not None and \
                    (info.source_size, info.source_mtime) != prev:
                info.writing = True
        writing = [r for r in records if r.writing]
        initial = self._initial_select
        self.records = list(records)
        self._update_watch_paths()
        if self.current_info is not None and \
                str(Path(self.current_info.path)) not in known_paths:
            self.current_info = None
            self.current_x = None
            self.current_preview = None
        if not records:
            self.data_panel.set_records([], None)
            self.signal_view.clear()
            self.status_label.setText("В папке данных нет записей")
            self.log(f"В {self.data_dir} нет записей", "warn")
            self._settle_attempts = 0
            self._settle_timer.stop()
            return
        current = self.current_info.path if self.current_info else self.settings.get("last_record")
        self.data_panel.set_records(records, current_path=current)
        if initial:
            self.log(f"Найдено записей: {len(records)} в {self.data_dir}")
        elif appeared:
            names = ", ".join(r.stem for r in appeared[:6])
            if len(appeared) > 6:
                names += f" и ещё {len(appeared) - 6}"
            self.log(f"Появились новые записи ({len(appeared)}): {names}. "
                     "Кнопка «Только новые» рассчитает их.", "ok")
            self.status_label.setText(
                f"Новых записей: {len(appeared)} — нажмите «Только новые»")
        if writing:
            self.log(f"Файлов ещё дописывается: {len(writing)} — "
                     "они будут пропущены до завершения", "warn")
        # Свежие/дописывающиеся файлы досканируем, пока они не устоятся:
        # так запись автоматически становится доступной без ручного F5.
        settling = bool(writing) or any(
            not r.cached and not r.error
            and time.time() - r.source_mtime < 30.0
            for r in records)
        if settling and self._settle_attempts < self._settle_limit:
            self._settle_attempts += 1
            self._settle_timer.start()
        else:
            self._settle_attempts = 0

    def _on_scan_failed(self, tb: str) -> None:
        self._initial_select = False
        self.log(f"Не удалось прочитать папку данных:\n{tb[-1200:]}", "error")
        self.status_label.setText("Ошибка чтения папки данных")

    def _on_scan_finished(self) -> None:
        worker = self.scan_worker
        self.scan_worker = None
        if worker is not None:
            worker.deleteLater()
        if self._pending_scan:
            self._pending_scan = False
            self._request_scan()
            return
        if self._initial_select:
            self._initial_select = False
            # не перебиваем последнюю открытую запись из настроек
            if self.current_info is None and not self.settings.get("last_record"):
                QTimer.singleShot(0, self.data_panel.select_first)

    # ---------- слежение за папкой ----------
    def _setup_watcher(self) -> None:
        self._watcher = QFileSystemWatcher(self)
        self._watcher.directoryChanged.connect(self._on_watched_change)
        self._watcher.fileChanged.connect(self._on_watched_change)
        self._update_watch_paths()

    def _watch_dirs(self) -> list[str]:
        paths: list[str] = []
        try:
            if not self.data_dir.is_dir():
                return paths
            paths.append(str(self.data_dir))
            for child in sorted(self.data_dir.iterdir())[:256]:
                try:
                    if child.is_dir() and not child.name.startswith("."):
                        paths.append(str(child))
                except OSError:
                    continue
        except OSError:
            return paths
        return paths

    def _watch_files(self) -> list[str]:
        # На Windows directoryChanged не приходит при дописывании файла, а
        # fileChanged — приходит. Поэтому пишущиеся записи тоже под наблюдением,
        # иначе файл навсегда остался бы «ещё пишется» до ручного F5.
        files: list[str] = []
        for info in self.records:
            if info.writing:
                files.append(str(Path(info.path)))
                if len(files) >= 128:
                    break
        return files

    def _update_watch_paths(self) -> None:
        if self._watcher is None:
            return
        wanted_dirs = self._watch_dirs()
        wanted_files = self._watch_files()
        current_dirs = self._watcher.directories()
        current_files = self._watcher.files()
        remove = [p for p in current_dirs if p not in wanted_dirs]
        add = [p for p in wanted_dirs if p not in current_dirs]
        if remove:
            self._watcher.removePaths(remove)
        if add:
            self._watcher.addPaths(add)
        remove = [p for p in current_files if p not in wanted_files]
        add = [p for p in wanted_files if p not in current_files]
        if remove:
            self._watcher.removePaths(remove)
        if add:
            self._watcher.addPaths(add)

    def _on_watched_change(self, _path: str) -> None:
        # Дебаунс: осциллограф пишет файл кусками, обновляемся не чаще 1.5 с.
        self._scan_timer.start()

    def on_record_selected(self, info: rawdata.RecordInfo) -> None:
        if self.worker is not None or info is None:
            return
        if info.error:
            QMessageBox.warning(self, "Ошибка файла", info.error)
            return
        if info.writing:
            self.status_label.setText(
                f"{info.file.name}: файл ещё дописывается — дождитесь завершения")
            self.log(f"{info.file.name}: файл ещё дописывается, пропускаю", "warn")
            return
        if (self.current_info is not None and
                str(Path(self.current_info.path)) == str(Path(info.path)) and
                self.current_x is not None and self.current_preview is not None):
            return
        self.current_info = info
        self.current_x = None
        self.current_preview = None
        self.params_panel.set_source(info, None)
        self.status_label.setText(f"Загрузка {info.file.name}…")
        self._start_job(
            tasks.prepare_and_preview, Path(info.path), info.fs, self.cache_dir,
            on_done=self._on_record_loaded,
            busy_text=f"Загрузка {info.file.name}…",
        )

    def _on_record_loaded(self, result) -> None:
        info, preview = result
        for i, old in enumerate(self.records):
            if str(Path(old.path)) == str(Path(info.path)):
                self.records[i] = info
        self.current_info = info
        self.current_preview = preview
        self.current_x = rawdata.open_signal(info)
        self.data_panel.update_record(info)
        self.signal_view.set_record(info, self.current_x, preview)
        self.params_panel.set_source(info, preview)
        self.setWindowTitle(f"{config.APP_NAME} — {info.file.name}")
        self.settings["last_record"] = info.path
        self._refresh_phase_runs()
        self.tabs.setCurrentWidget(self.signal_view)
        self.status_label.setText(
            f"{info.file.name}: {info.n:,} отсчётов, {info.duration * 1e3:.3f} мс, "
            f"f₀ ≈ {float(preview.get('fc') or 0) / 1e6:.6f} МГц".replace(",", " ")
        )
        self.log(f"Загружено: {info.file.name} (fs={info.fs / 1e9:.6f} ГГц, "
                 f"{info.n} отсчётов, f0≈{float(preview.get('fc') or 0) / 1e6:.6f} МГц)")

    # ==================== расчёты ====================
    def _start_job(self, fn, *args, on_done: Callable[[Any], None],
                   busy_text: str, **kwargs) -> None:
        if self.worker is not None:
            QMessageBox.information(self, "Подождите", "Другой расчёт ещё выполняется.")
            return
        worker = Worker(fn, *args, **kwargs)
        self.worker = worker
        self._job_on_done = on_done
        self._job_failed = False
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_job_ok)
        worker.failed.connect(self._on_job_failed)
        worker.cancelled.connect(self._on_job_cancelled)
        worker.finished.connect(self._on_job_finished)
        self._set_busy(True, busy_text)
        self.progress.setValue(0)
        worker.start()

    def _on_job_ok(self, result) -> None:
        callback = self._job_on_done
        self._job_on_done = None
        if callback is None:
            return
        try:
            callback(result)
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            self.log(tb, "error")
            QMessageBox.critical(self, "Ошибка интерфейса", tb[-1500:])

    def _on_job_failed(self, tb: str) -> None:
        self._job_failed = True
        self._job_on_done = None
        self.log(tb, "error")
        self._set_busy(False)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Ошибка расчёта")
        last = [line for line in tb.strip().splitlines() if line.strip()]
        box.setText(last[-1] if last else "Неизвестная ошибка")
        box.setInformativeText("Подробности — в журнале внизу окна и в файле "
                               "Results/pmview.log")
        box.setDetailedText(tb)
        box.exec()

    def _on_job_cancelled(self) -> None:
        self._job_on_done = None
        self.log("Расчёт остановлен пользователем", "warn")
        self.status_label.setText("Остановлено")
        # часть пакета могла успеть сохраниться — обновим галерею и кэш-метки
        self._refresh_results()
        QTimer.singleShot(150, self._scan_data)

    def _on_job_finished(self) -> None:
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.deleteLater()
        self._set_busy(False)

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress.setValue(pct)
        self.status_label.setText(msg)

    def _set_busy(self, busy: bool, text: str = "") -> None:
        self._busy = busy
        self.data_panel.set_enabled(not busy)
        self.params_panel.set_enabled(not busy)
        for act in (self.act_open, self.act_refresh, self.act_prepare,
                    self.act_demod, self.act_demod_all, self.act_demod_new,
                    self.act_density):
            act.setEnabled(not busy)
        self.act_stop.setEnabled(busy)
        self.progress.setVisible(busy)
        self.btn_cancel.setVisible(busy)
        self.btn_cancel.setEnabled(True)
        if busy:
            self.progress.setValue(0)
            self.status_label.setText(text)
        else:
            self.progress.setValue(0)

    def cancel_job(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.btn_cancel.setEnabled(False)
            self.status_label.setText("Останавливаю…")

    def run_demod(self) -> None:
        if self.worker is not None:
            return
        if self.current_info is None:
            QMessageBox.information(self, "Нет записи", "Сначала выберите запись в списке слева.")
            return
        try:
            params = self.params_panel.demod_params()
        except ValueError as exc:
            QMessageBox.warning(self, "Параметры", str(exc))
            return
        self._last_demod_params = params
        self._start_job(
            tasks.demod_one, self.current_info, params, self.cache_dir, self.store,
            on_done=self._on_demod_done,
            busy_text=f"Демодуляция {self.current_info.file.name}…",
        )

    @staticmethod
    def _carrier_pair(entry: dict[str, Any], data: dict[str, Any]) -> tuple[float, float]:
        """(несущая результата, автооценка несущей) для подписи и карточки.

        В ручном режиме несущая результата — заданное значение, а автооценка
        (уточнённая по наклону фазы) идёт отдельной справкой.
        """
        resolved = entry.get("resolved") or {}
        reported = float(data.get("fc") or resolved.get("fc") or 0.0)
        estimate_value = resolved.get("fc_fine")
        if estimate_value is None:
            estimate_value = data.get("fc_estimate")
        if estimate_value is None:
            estimate_value = resolved.get("fc")
        estimate = float(estimate_value or reported or 0.0)
        return reported, estimate

    def _on_demod_done(self, outcome: dict[str, Any]) -> None:
        entry = outcome.get("entry")
        data = outcome.get("data")
        if entry is None or data is None:
            return
        reported_fc, estimate_fc = self._carrier_pair(entry, data)
        self._phase_entry_id = entry["id"]
        self.phase_view.set_result(data, entry)
        self._refresh_compare_runs()
        self.tabs.setCurrentWidget(self.phase_view)
        if self.current_info is not None:
            # в записи и превью храним именно автооценку — поле несущей в
            # ручном режиме показывает заданное значение
            self.current_info.fc = estimate_fc
            self.data_panel.update_record(self.current_info)
            if self.current_preview is not None:
                self.current_preview["fc"] = estimate_fc
            self.params_panel.update_carrier(estimate_fc)
        self._refresh_results(select_id=entry["id"])
        self.params_panel.select_run_for_channel(entry.get("channel"), entry["id"])
        self.status_label.setText(f"Фаза сохранена: {entry['id']}")
        note = ""
        if estimate_fc and abs(estimate_fc - reported_fc) > 0.5:
            note = f" (оценка по фазе {estimate_fc / 1e6:.6f} МГц)"
        self.log(f"Фаза: {entry['id']} · f0={reported_fc / 1e6:.6f} МГц{note} · "
                 f"{len(data.get('t', []))} отсчётов")

    def _batch_workers(self, records: list[rawdata.RecordInfo]) -> int:
        """Сколько процессов реально пойдёт в пакет (ядра + свободная память)."""
        return tasks.plan_workers(records, self.params_panel.batch_workers())

    def _start_demod_batch(self, records: list[rawdata.RecordInfo], params) -> None:
        if not records:
            return
        workers = self._batch_workers(records)
        suffix = f" · до {workers} процессов" if workers > 1 else ""
        self._start_job(
            tasks.demod_many, records, params, self.cache_dir, self.store,
            workers=workers,
            on_done=self._on_demod_many_done,
            busy_text=f"Демодуляция {len(records)} записей{suffix}…",
        )

    def run_demod_all(self) -> None:
        if self.worker is not None:
            return
        records = [r for r in self.records if not r.error]
        if not records:
            QMessageBox.information(self, "Нет записей", "В папке данных нет записей.")
            return
        try:
            params = self.params_panel.demod_params()
        except ValueError as exc:
            QMessageBox.warning(self, "Параметры", str(exc))
            return
        self._start_demod_batch(records, params)

    def run_demod_new(self) -> None:
        """Рассчитать только записи, для которых ещё нет сохранённой фазы."""
        if self.worker is not None:
            return
        records = [r for r in self.records if not r.error]
        if not records:
            QMessageBox.information(self, "Нет записей", "В папке данных нет записей.")
            return
        fresh = tasks.select_new_records(records, self.store)
        if not fresh:
            QMessageBox.information(
                self, "Новых записей нет",
                "Для всех записей в папке уже есть сохранённый расчёт фазы.")
            self.status_label.setText("Новых записей нет — всё уже рассчитано")
            return
        try:
            params = self.params_panel.demod_params()
        except ValueError as exc:
            QMessageBox.warning(self, "Параметры", str(exc))
            return
        self.log(f"Новых записей для расчёта: {len(fresh)}")
        self._start_demod_batch(fresh, params)

    @staticmethod
    def _short_error(text: str) -> str:
        lines = [line.strip() for line in str(text).strip().splitlines() if line.strip()]
        return lines[-1][:300] if lines else "неизвестная ошибка"

    def _on_demod_many_done(self, result: dict[str, Any]) -> None:
        outcomes = result.get("outcomes") or []
        errors = result.get("errors") or []
        chosen = None
        if outcomes:
            if self.current_info is not None:
                chosen = next((o for o in outcomes
                               if str(o["entry"].get("source", "")) ==
                               str(Path(self.current_info.path).resolve())), None)
                if chosen is None:
                    chosen = next((o for o in outcomes
                                   if (o["entry"].get("channel") or "") ==
                                   (self.current_info.channel or "")), None)
            chosen = chosen or outcomes[-1]
            entry = chosen["entry"]
            self._phase_entry_id = entry["id"]
            try:
                data = self.store.load_phase(entry)
            except Exception as exc:  # noqa: BLE001
                self.log(f"Не удалось открыть {entry['id']}: {exc}", "warn")
            else:
                self.phase_view.set_result(data, entry)
                _, estimate_fc = self._carrier_pair(entry, data)
                self.params_panel.update_carrier(estimate_fc)
                self._refresh_compare_runs()
                self.tabs.setCurrentWidget(self.phase_view)
        self._refresh_results(select_id=chosen["entry"]["id"] if chosen else None)
        if chosen is not None:
            last = chosen["entry"]
            self.params_panel.select_run_for_channel(last.get("channel"), last["id"])
        msg = f"Готово: {len(outcomes)} расчётов"
        if errors:
            msg += f", ошибок: {len(errors)}"
        self.status_label.setText(msg)
        self.log(msg, "ok" if not errors else "warn")
        if errors:
            text = "\n".join(f"{Path(p).name}: {self._short_error(e)}"
                             for p, e in errors[:12])
            QMessageBox.warning(self, "Часть записей не обработана", text)
        # после пакета обновить пометки кэша в списке записей
        QTimer.singleShot(150, self._scan_data)

    def run_density(self) -> None:
        if self.worker is not None:
            return
        a, b = self.params_panel.selected_run_ids()
        if not a or not b:
            QMessageBox.information(self, "Пара каналов", "Выберите два канала с разными λ.")
            return
        entry_a = self.store.get(a)
        entry_b = self.store.get(b)
        if entry_a is None or entry_b is None:
            QMessageBox.warning(self, "Результат не найден",
                                "Один из выбранных расчётов фазы пропал из индекса.")
            return
        try:
            params = self.params_panel.density_params()
        except ValueError as exc:
            QMessageBox.warning(self, "Параметры", str(exc))
            return
        self._start_job(
            tasks.density_from_entries, entry_a, entry_b, params, self.store,
            on_done=self._on_density_done,
            busy_text="Двухцветная интерферометрия…",
        )

    def _on_density_done(self, result: dict[str, Any]) -> None:
        entry = result.get("entry")
        data = result.get("data")
        if entry is None or data is None:
            return
        self._density_entry_id = entry["id"]
        self.density_view.set_result(data, entry)
        self.tabs.setCurrentWidget(self.density_view)
        self._refresh_results(select_id=entry["id"])
        summary = data.get("summary") or {}
        self.status_label.setText(
            f"Плотность сохранена: {entry['id']} · "
            f"СКО Ne {float(summary.get('ne_std', 0)) * 1e-17:.3f}·10¹⁷ м⁻²")
        self.log(f"Плотность: {entry['id']} · Ne СКО "
                 f"{float(summary.get('ne_std', 0)) * 1e-17:.3f}e17 м^-2 · dL СКО "
                 f"{float(summary.get('dl_std', 0)) * 1e9:.3f} нм")

    def prepare_all(self) -> None:
        if self.worker is not None:
            return
        records = [r for r in self.records if not r.error]
        if not records:
            return
        workers = self._batch_workers(records)
        suffix = f" · до {workers} процессов" if workers > 1 else ""
        self._start_job(
            tasks.prepare_all, records, self.cache_dir, None,
            workers=workers,
            on_done=self._on_prepare_all_done,
            busy_text=f"Подготовка {len(records)} записей{suffix}…",
        )

    def _on_prepare_all_done(self, result: dict[str, Any]) -> None:
        prepared = result.get("records") or []
        errors = result.get("errors") or []
        by_path = {str(Path(r.path)): r for r in prepared}
        for i, old in enumerate(self.records):
            new = by_path.get(str(Path(old.path)))
            if new is not None:
                self.records[i] = new
        current = self.current_info.path if self.current_info else None
        self.data_panel.set_records(self.records, current_path=current)
        text = f"Кэш готов: {len(prepared)} записей"
        if errors:
            text += f", ошибок: {len(errors)}"
            QMessageBox.warning(self, "Ошибки подготовки",
                                "\n".join(f"{Path(p).name}: {e}" for p, e in errors[:12]))
        self.log(text, "ok" if not errors else "warn")
        self.status_label.setText(text)

    # ==================== пара и окно привязки ====================
    def on_pair_changed(self, a: str, b: str) -> None:
        if not a or not b:
            self.density_view.clear()
            return
        entry_a = self.store.get(a)
        entry_b = self.store.get(b)
        if entry_a is None or entry_b is None:
            return
        try:
            d1 = self.store.load_phase(entry_a)
            d2 = self.store.load_phase(entry_b)
        except Exception as exc:  # noqa: BLE001
            self.log(f"Не удалось загрузить фазы пары: {exc}", "error")
            return
        start = max(float(d1["t"][0]), float(d2["t"][0]))
        end = min(float(d1["t"][-1]), float(d2["t"][-1]))
        if not end > start:
            self.log("У пары нет общего интервала времени", "warn")
            return
        try:
            ref_start, ref_end = self.params_panel.ref_window_seconds()
        except ValueError:
            ref_start = ref_end = -1.0
        if not (start <= ref_start < ref_end <= end):
            ref_start = start + 0.05 * (end - start)
            ref_end = start + 0.18 * (end - start)
            self._syncing_ref = True
            self.params_panel.set_ref_window(ref_start, ref_end)
            self._syncing_ref = False
        label_a = entry_a.get("channel") or "A"
        label_b = entry_b.get("channel") or "B"
        self.density_view.set_preview(d1, d2, ref_start, ref_end, label_a, label_b)
        self.status_label.setText(
            f"Пара {label_a} + {label_b}: выберите опорное окно и нажмите «Рассчитать плотность»")

    def on_density_region(self, start: float, end: float) -> None:
        self._syncing_ref = True
        self.params_panel.set_ref_window(start, end)
        self._syncing_ref = False

    def on_ref_changed(self, start: float, end: float) -> None:
        if self._syncing_ref:
            return
        self.density_view.set_ref_window(start, end)

    def crop_from_selection(self) -> None:
        start, end = self.signal_view.region_seconds()
        self.params_panel.set_crop_window(start, end)
        self.log(f"Окно анализа: {start * 1e3:+.3f}…{end * 1e3:+.3f} мс")
        self.status_label.setText("Окно анализа взято из выделения на графике сигнала")

    def ref_from_selection(self) -> None:
        start, end = self.signal_view.region_seconds()
        self._syncing_ref = True
        self.params_panel.set_ref_window(start, end)
        self._syncing_ref = False
        self.density_view.set_ref_window(start, end)
        self.status_label.setText("Опорное окно взято из выделения на графике сигнала")

    # ==================== результаты ====================
    def _refresh_results(self, select_id: str | None = None,
                         initial: bool = False) -> None:
        if initial and not self.settings.get("legacy_imported"):
            try:
                count = self.store.import_legacy(self.data_dir)
            except Exception as exc:  # noqa: BLE001
                self.log(f"Импорт старых результатов не удался: {exc}", "warn")
                count = 0
            self.settings["legacy_imported"] = True
            if count:
                self.log(f"Импортировано старых результатов: {count}", "ok")
        runs = self.store.load()
        if not runs and any(self.results_dir.glob("*/run.json")):
            runs = self.store.rebuild()
        self.results_view.set_runs(runs, select_id=select_id)
        self._refresh_phase_runs()

    def _refresh_phase_runs(self) -> None:
        runs = [r for r in self.store.load() if r.get("kind") == "demod"]
        shot = self.current_info.shot if self.current_info else ""
        self.params_panel.set_phase_runs(runs, shot)
        self._refresh_compare_runs()

    def _refresh_compare_runs(self) -> None:
        runs = [r for r in self.store.load() if r.get("kind") == "demod"]
        self.phase_view.set_compare_runs(runs, self._phase_entry_id)

    def show_run(self, run_id: str) -> None:
        if not run_id:
            return
        entry = self.store.get(run_id)
        if entry is None:
            QMessageBox.warning(self, "Не найдено", f"Расчёт {run_id} не найден в индексе.")
            return
        try:
            if entry.get("kind") == "demod":
                data = self.store.load_phase(entry)
                self._phase_entry_id = run_id
                self.phase_view.set_result(data, entry)
                self._refresh_compare_runs()
                self.tabs.setCurrentWidget(self.phase_view)
                self.results_view.select_run(run_id)
                self.log(f"Открыт результат: {run_id}")
                self.status_label.setText(f"Просмотр: {run_id}")
            else:
                data = self.store.load_density(entry)
                self._density_entry_id = run_id
                self.density_view.set_result(data, entry)
                self.tabs.setCurrentWidget(self.density_view)
                self.results_view.select_run(run_id)
                self.log(f"Открыт результат: {run_id}")
                self.status_label.setText(f"Просмотр: {run_id}")
        except Exception as exc:  # noqa: BLE001
            self.log(f"Не удалось открыть {run_id}: {exc}", "error")
            QMessageBox.critical(self, "Ошибка", f"Не удалось открыть результат:\n{exc}")

    def on_compare(self, run_id: str) -> None:
        if not run_id:
            self.phase_view.set_compare_data(None)
            return
        entry = self.store.get(run_id)
        if entry is None:
            return
        try:
            self.phase_view.set_compare_data(self.store.load_phase(entry))
        except Exception as exc:  # noqa: BLE001
            self.log(f"Сравнение не удалось: {exc}", "warn")

    def delete_run(self, run_id: str) -> None:
        entry = self.store.get(run_id)
        if entry is None:
            return
        if entry.get("legacy"):
            text = ("Убрать карточку из списка? Файлы в папке Data останутся на месте.")
        else:
            text = (f"Удалить папку результата {entry.get('dir', run_id)}?\n"
                    "Файлы npz, csv и png будут удалены безвозвратно.")
        answer = QMessageBox.question(self, "Удаление", text,
                                      QMessageBox.StandardButton.Yes
                                      | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.store.remove(run_id, delete_files=not entry.get("legacy"))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка удаления", str(exc))
            return
        if self._phase_entry_id == run_id:
            self._phase_entry_id = None
            self.phase_view.clear()
        if self._density_entry_id == run_id:
            self._density_entry_id = None
            self.density_view.clear()
        self._refresh_results()
        self.log(f"Удалён результат: {run_id}", "warn")
        self.status_label.setText("Результат удалён")

    def import_legacy(self) -> None:
        try:
            count = self.store.import_legacy(self.data_dir)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Импорт", str(exc))
            return
        self.settings["legacy_imported"] = True
        self._refresh_results()
        self.log(f"Импортировано старых результатов: {count}", "ok")
        self.status_label.setText(f"Импортировано: {count}")

    # ==================== тема и настройки ====================
    def _toggle_theme(self, dark: bool) -> None:
        app = QApplication.instance()
        if app is not None:
            theme.apply_theme(app, dark)
        # заставить перерисоваться все виджеты (особенно в QScrollArea)
        for widget in self.findChildren(QWidget):
            style = widget.style()
            style.unpolish(widget)
            style.polish(widget)
            widget.update()
        for view in (self.signal_view, self.phase_view, self.density_view):
            view.apply_theme(dark)
        for panel in (self.params_panel, self.data_panel):
            panel.update()
            panel.repaint()
        self.settings["theme"] = "dark" if dark else "light"
        self.log(f"Тема: {'тёмная' if dark else 'светлая'}")

    def _apply_theme(self, dark: bool) -> None:
        self.act_theme.blockSignals(True)
        self.act_theme.setChecked(dark)
        self.act_theme.blockSignals(False)
        self._toggle_theme(dark)

    def _params_dock_width(self) -> int:
        """Ширина правой панели, при которой форма не обрезается."""
        hint = int(self.params_panel.minimumSizeHint().width())
        return max(460, hint + 30)

    def _restore_settings(self) -> None:
        layout_reset = self.settings.get("layout_version") != config.LAYOUT_VERSION
        if layout_reset:
            # Раскладка правой панели менялась (добавлены новые элементы).
            # Старый window_state может сжать док до нерабочей ширины или
            # наложить панели друг на друга — сбрасываем только раскладку,
            # размер и положение окна сохраняем.
            self.settings["window_state"] = None
            self.settings["layout_version"] = config.LAYOUT_VERSION
        geometry = self.settings.get("geometry")
        if geometry:
            try:
                self.restoreGeometry(QByteArray.fromBase64(geometry.encode("ascii")))
            except Exception:  # noqa: BLE001
                pass
        state = self.settings.get("window_state")
        if state:
            try:
                self.restoreState(QByteArray.fromBase64(state.encode("ascii")))
            except Exception:  # noqa: BLE001
                pass
        self.params_panel.set_params(self.settings.get("demod") or {},
                                     self.settings.get("density") or {})
        try:
            preferred = int(self.settings.get("workers") or batch.auto_workers())
        except (TypeError, ValueError):
            preferred = batch.auto_workers()
        self.params_panel.set_batch_workers(preferred)
        dark = self.settings.get("theme") == "dark"
        self._apply_theme(dark)
        # Ширину считаем после применения QSS: стиль меняет отступы и
        # минимальный размер формы.
        dock_width = self._params_dock_width()
        self.right_dock.setMinimumWidth(dock_width)
        self.resizeDocks([self.left_dock], [330], Qt.Orientation.Horizontal)
        self.resizeDocks([self.right_dock], [dock_width], Qt.Orientation.Horizontal)
        self.resizeDocks([self.log_dock], [110], Qt.Orientation.Vertical)
        log_visible = bool(self.settings.get("log_visible", True))
        self.act_log.blockSignals(True)
        self.act_log.setChecked(log_visible)
        self.act_log.blockSignals(False)
        self.log_dock.setVisible(log_visible)
        if layout_reset:
            self.log("Раскладка панелей обновлена — сохранённое расположение сброшено",
                     "warn")

    def _save_settings(self) -> None:
        try:
            demod = self.params_panel.demod_params().to_dict()
        except Exception:  # noqa: BLE001
            demod = self.settings.get("demod") or {}
        try:
            density = self.params_panel.density_params().to_dict()
        except Exception:  # noqa: BLE001
            density = self.settings.get("density") or {}
        self.settings.update({
            "data_dir": str(self.data_dir),
            "cache_dir": str(self.cache_dir),
            "results_dir": str(self.results_dir),
            "theme": "dark" if self.act_theme.isChecked() else "light",
            "last_record": self.current_info.path if self.current_info else None,
            "demod": demod,
            "density": density,
            "workers": self.params_panel.batch_workers(),
            "geometry": bytes(self.saveGeometry().toBase64()).decode("ascii"),
            "window_state": bytes(self.saveState().toBase64()).decode("ascii"),
            "layout_version": config.LAYOUT_VERSION,
            "log_visible": self.log_dock.isVisible(),
        })
        try:
            config.save_settings(self.settings)
        except OSError as exc:
            self.log(f"Настройки не сохранены: {exc}", "warn")

    def _reset_layout(self) -> None:
        self.left_dock.setVisible(True)
        self.right_dock.setVisible(True)
        self.log_dock.setVisible(True)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.left_dock)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.right_dock)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)
        self.resizeDocks([self.left_dock], [300], Qt.Orientation.Horizontal)
        self.resizeDocks([self.right_dock], [self._params_dock_width()],
                         Qt.Orientation.Horizontal)
        self.resizeDocks([self.log_dock], [110], Qt.Orientation.Vertical)
        self.act_log.setChecked(True)

    def open_data_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Папка с записями", str(self.data_dir))
        if not chosen:
            return
        self.data_dir = Path(chosen)
        self.current_info = None
        self.current_x = None
        self.current_preview = None
        self.records = []
        self.data_panel.set_records([], None)
        self.signal_view.clear()
        self.settings["legacy_imported"] = False
        self.log(f"Папка данных: {self.data_dir}")
        self._update_watch_paths()
        self._refresh_results(initial=True)
        self._scan_data(initial=True)

    def open_path(self, path: str) -> None:
        target = Path(path)
        if not target.exists():
            QMessageBox.warning(self, "Нет файла", f"Путь не существует:\n{target}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def open_readme(self) -> None:
        if config.README_PATH.exists():
            self.open_path(str(config.README_PATH))
        else:
            QMessageBox.information(self, "README", "Файл README.md не найден.")

    def about(self) -> None:
        QMessageBox.about(
            self, "О программе",
            f"<b>{config.APP_NAME}</b> {config.APP_VERSION}<br>"
            "Просмотр записей с фазовой модуляцией и двухцветная интерферометрия.<br><br>"
            "Демодуляция: перенос на нулевую частоту, децимация, фильтрация фазы.<br>"
            "Результаты: <code>Results/&lt;id&gt;/</code>, кэш: <code>cache/</code>.<br><br>"
            "Обозначения: f<sub>0</sub> — несущая, f<sub>ф</sub> — частота дискретизации фазы."
        )

    def log(self, message: str, level: str = "info") -> None:
        dark = bool(getattr(self, "act_theme", None) and self.act_theme.isChecked())
        colors = {
            "info": "#94a3b8" if dark else "#475569",
            "ok": "#34d399" if dark else "#059669",
            "warn": "#fbbf24" if dark else "#b45309",
            "error": "#f87171" if dark else "#b91c1c",
        }
        color = colors.get(level, colors["info"])
        ts = datetime.now().strftime("%H:%M:%S")
        safe = html.escape(str(message)).replace("\n", "<br>")
        try:
            self.log_view.appendHtml(
                f"<span style='color:{color}'>[{ts}] {safe}</span>")
            sb = self.log_view.verticalScrollBar()
            sb.setValue(sb.maximum())
        except Exception:  # noqa: BLE001
            pass
        try:
            with (self.results_dir / "pmview.log").open("a", encoding="utf-8") as fh:
                fh.write(f"{datetime.now().isoformat(timespec='seconds')} {level.upper()} "
                         f"{message}\n")
        except OSError:
            pass

    def closeEvent(self, event) -> None:  # noqa: N802
        self._scan_timer.stop()
        self._settle_timer.stop()
        if self.worker is not None:
            answer = QMessageBox.question(
                self, "Расчёт выполняется",
                "Текущий расчёт ещё идёт. Остановить его и выйти?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.worker.stop()
            if not self.worker.wait(30000):
                # Дочерние процессы могли застрять в чтении/расчёте, которое
                # нельзя прервать кооперативно; жёсткий terminate потока опасен,
                # поэтому сначала завершаем процессы пула.
                killed = batch.terminate_active()
                self.log(f"Расчёт не остановился за 30 с: прервано процессов — {killed}",
                         "warn")
                if not self.worker.wait(5000):
                    self.worker.terminate()
                    self.worker.wait(1000)
        if self.scan_worker is not None:
            self.scan_worker.stop()
            if not self.scan_worker.wait(10000):
                # сканирование только читает файлы — прерываем без потерь
                self.scan_worker.terminate()
                self.scan_worker.wait(1000)
        if self._watcher is not None:
            self._watcher.removePaths(self._watcher.directories() + self._watcher.files())
            self._watcher.deleteLater()
            self._watcher = None
        self._save_settings()
        event.accept()
