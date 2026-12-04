"""Фоновый поток для тяжёлых операций."""

from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal

from ..errors import Cancelled


class Worker(QThread):
    progress = Signal(int, str)
    finished_ok = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def _progress(self, frac: float, msg: str) -> None:
        self.progress.emit(int(max(0.0, min(1.0, float(frac))) * 100), str(msg))

    def _should_stop(self) -> bool:
        return self._stop

    def run(self) -> None:
        try:
            result = self._fn(*self._args, progress=self._progress,
                              stop=self._should_stop, **self._kwargs)
        except Cancelled:
            self.cancelled.emit()
        except Exception:  # noqa: BLE001 — traceback показываем пользователю
            self.failed.emit(traceback.format_exc())
        else:
            self.finished_ok.emit(result)
