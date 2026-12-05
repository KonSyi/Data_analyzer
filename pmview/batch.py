"""Параллельный пакетный расчёт в дочерних процессах.

Один пул процессов на пакет:

* каждый расчёт идёт в отдельном процессе, поэтому падение (segfault,
  нехватка памяти, зависание разбора «плохого» файла) не роняет программу —
  запись просто помечается ошибкой, а пакет продолжается;
* число процессов ограничено и ядрами, и свободной памятью (чтение
  текстовой записи на 450 МБ занимает ~1,5 ГБ в пике, поэтому «по числу
  ядер» запускать нельзя);
* «Остановить» передаётся детям через общий :class:`multiprocessing.Event`,
  сценарии проверяют его между этапами и прерываются без ``terminate()``.

Модуль намеренно не импортирует остальные части ``pmview``: его импортируют
и родитель, и дочерние процессы.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import Any, Callable, Sequence

Progress = Callable[[float, str], None] | None
Stop = Callable[[], bool] | None

#: Сколько процессов запускать автоматически, если пользователь не выбрал.
MAX_AUTO_WORKERS = 8
#: Сколько задач держать в очереди на процесс (запас, чтобы процессы не ждали).
SUBMIT_AHEAD = 2
#: Доля свободной памяти, которую разрешено занять пакету.
MEMORY_SHARE = 0.6

_WORKER_STOP: Any = None
#: Текущий пул (один на процесс-родитель) — для аварийной остановки из GUI.
_ACTIVE_EXECUTOR: Any = None


@contextlib.contextmanager
def _active_pool(**kwargs: Any):
    """Пул, ссылка на который доступна :func:`terminate_active`."""
    global _ACTIVE_EXECUTOR
    executor = ProcessPoolExecutor(**kwargs)
    _ACTIVE_EXECUTOR = executor
    try:
        with executor:
            yield executor
    finally:
        _ACTIVE_EXECUTOR = None


def terminate_active() -> int:
    """Аварийно завершить дочерние процессы текущего пакета.

    Используется только когда пользователь закрывает окно, а расчёт не
    остановился за отведённое время (например, застрял в чтении огромного
    файла, которое нельзя прервать). Возвращает число завершённых процессов.
    """
    executor = _ACTIVE_EXECUTOR
    if executor is None:
        return 0
    processes = getattr(executor, "_processes", None) or {}
    killed = 0
    for process in list(processes.values()):
        try:
            if process.is_alive():
                process.terminate()
                killed += 1
        except Exception:  # noqa: BLE001 — аварийный путь не должен падать
            continue
    return killed


# ---------------------------------------------------------------------------
# Планирование числа процессов
# ---------------------------------------------------------------------------
def auto_workers() -> int:
    """Число процессов по умолчанию: по ядрам, но не больше MAX_AUTO_WORKERS."""
    cpu = os.cpu_count() or 1
    return max(1, min(cpu, MAX_AUTO_WORKERS))


def max_workers() -> int:
    """Верхняя граница выбора пользователя — число ядер."""
    return max(1, os.cpu_count() or 1)


def available_ram_gb() -> float | None:
    """Свободная физическая память, ГБ (``None`` — узнать не удалось)."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return float(status.ullAvailPhys) / 1e9
        else:
            with open("/proc/meminfo", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return float(line.split()[1]) / 1e6
    except Exception:  # noqa: BLE001 — без оценки памяти работаем по числу ядер
        return None
    return None


def safe_workers(requested: int, peak_bytes: float | None = None) -> int:
    """Ограничить число процессов ядрами и свободной памятью.

    ``peak_bytes`` — ожидаемый пик памяти на один процесс. Если он неизвестен,
    ограничение только по ядрам.
    """
    cpu = os.cpu_count() or 1
    workers = max(1, min(int(requested or 1), cpu))
    ram = available_ram_gb()
    if ram and peak_bytes and peak_bytes > 0:
        by_memory = int(ram * MEMORY_SHARE * 1e9 / float(peak_bytes))
        workers = max(1, min(workers, by_memory))
    return workers


# ---------------------------------------------------------------------------
# Остановка из родителя
# ---------------------------------------------------------------------------
def _worker_init(stop_event: Any) -> None:
    global _WORKER_STOP
    _WORKER_STOP = stop_event


def worker_stop() -> Stop:
    """``stop``-функция для сценария внутри дочернего процесса."""
    event = _WORKER_STOP
    if event is None:
        return None
    return event.is_set


# ---------------------------------------------------------------------------
# Результаты
# ---------------------------------------------------------------------------
@dataclass
class ItemResult:
    index: int
    value: Any = None
    error: str | None = None
    cancelled: bool = False
    elapsed: float = 0.0


@dataclass
class BatchResult:
    results: list[ItemResult]
    cancelled: bool
    workers: int

    @property
    def done(self) -> int:
        return sum(1 for r in self.results if r.value is not None or r.error)


def _parse_child_result(index: int, value: Any) -> ItemResult:
    """Разобрать ответ дочернего процесса: ``{ok|error|cancelled: ...}``."""
    if isinstance(value, dict):
        if value.get("cancelled"):
            return ItemResult(index, cancelled=True)
        if value.get("error"):
            return ItemResult(index, value=value, error=str(value["error"]))
    return ItemResult(index, value=value)


def run_tasks(
    fn: Callable[[Any], Any],
    items: Sequence[Any],
    workers: int,
    *,
    progress: Progress = None,
    stop: Stop = None,
    labels: Sequence[str] | None = None,
    on_result: Callable[[ItemResult], None] | None = None,
) -> BatchResult:
    """Выполнить ``fn(item)`` для всех ``items`` в пуле процессов.

    ``fn`` вызывается в дочернем процессе, получает один элемент и должна
    вернуть словарь ``{"ok": True, ...}``, ``{"error": traceback}`` или
    ``{"cancelled": True}``. Проверять остановку внутри ``fn`` нужно через
    :func:`worker_stop`.

    ``on_result`` вызывается в родительском процессе по мере готовности
    записей (удобно для пошаговой записи в индекс), ``progress`` получает
    долю 0…1 и текст статуса.
    """
    items = list(items)
    total = len(items)
    results = [ItemResult(index=i) for i in range(total)]
    if total == 0:
        return BatchResult(results, False, 1)

    workers = max(1, min(int(workers or 1), total))
    labels = list(labels) if labels is not None else [f"запись {i + 1}" for i in range(total)]
    ctx = mp.get_context("spawn")
    stop_event = ctx.Event()
    window = max(1, workers * SUBMIT_AHEAD)
    next_index = 0
    done = 0
    cancelled = False
    pending: dict[Any, int] = {}
    started: dict[int, float] = {}
    began = time.perf_counter()

    if progress:
        progress(0.0, f"Пакет: {total} записей, процессов: {workers}")

    def account(index: int, result: ItemResult) -> None:
        nonlocal done
        done += 1
        if result.error is None and not result.cancelled:
            result.elapsed = time.perf_counter() - started.get(index, began)
        if on_result is not None:
            try:
                on_result(result)
            except Exception:  # noqa: BLE001 — сбой сохранения карточки не должен ронять пакет
                result.error = traceback.format_exc()
        if progress:
            message = f"[{done}/{total}] {labels[index]}"
            if result.error is not None:
                message += " — ошибка"
            elif result.cancelled:
                message += " — остановлено"
            progress(done / total, message)

    while next_index < total and not cancelled:
        try:
            with _active_pool(
                max_workers=workers,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(stop_event,),
            ) as executor:
                while next_index < total and len(pending) < window:
                    future = executor.submit(fn, items[next_index])
                    pending[future] = next_index
                    started[next_index] = time.perf_counter()
                    next_index += 1

                while pending:
                    if stop is not None and stop() and not cancelled:
                        cancelled = True
                        stop_event.set()
                        for future in list(pending):
                            future.cancel()

                    finished, _ = wait(list(pending), timeout=0.1,
                                       return_when=FIRST_COMPLETED)
                    for future in finished:
                        index = pending.pop(future)
                        if future.cancelled():
                            results[index] = ItemResult(index, cancelled=True)
                            continue
                        try:
                            value = future.result()
                        except BrokenProcessPool:
                            pending[future] = index
                            raise
                        except Exception:  # noqa: BLE001
                            results[index] = ItemResult(index, error=traceback.format_exc())
                        else:
                            results[index] = _parse_child_result(index, value)
                        result = results[index]
                        if result.cancelled:
                            cancelled = True
                            stop_event.set()
                        account(index, result)
                        if not cancelled:
                            while next_index < total and len(pending) < window:
                                new_future = executor.submit(fn, items[next_index])
                                pending[new_future] = next_index
                                started[next_index] = time.perf_counter()
                                next_index += 1

                    if cancelled:
                        for future in list(pending):
                            future.cancel()
                        # __exit__ пула дождётся выполняющихся: они прервутся
                        # сами, увидев stop_event на ближайшей проверке.
                        break
            if cancelled:
                # Запущенные задачи всё равно дошли до конца (или вернули
                # cancelled): их результаты ещё можно сохранить в индекс.
                for future, index in list(pending.items()):
                    if future.cancelled():
                        continue
                    try:
                        value = future.result(timeout=0)
                    except Exception:  # noqa: BLE001 — пул уже закрыт
                        continue
                    result = _parse_child_result(index, value)
                    results[index] = result
                    if not result.cancelled:
                        account(index, result)
                pending.clear()
                break
        except BrokenProcessPool:
            # Дочерний процесс умер (segfault, нехватка памяти, убит ОС).
            # Часть будущих задач могла уже успешно завершиться — их
            # результаты забираем, ошибкой помечаем только потерянные.
            for future, index in list(pending.items()):
                result = results[index]
                if (result.value is not None or result.error is not None
                        or result.cancelled):
                    continue
                if future.cancelled():
                    results[index] = ItemResult(index, cancelled=True)
                    continue
                recovered = None
                if future.done():
                    try:
                        recovered = _parse_child_result(index, future.result(timeout=0))
                    except BrokenProcessPool:
                        recovered = None
                    except Exception:  # noqa: BLE001
                        results[index] = ItemResult(index, error=traceback.format_exc())
                        account(index, results[index])
                        continue
                if recovered is not None:
                    results[index] = recovered
                    if not recovered.cancelled:
                        account(index, recovered)
                    continue
                results[index] = ItemResult(
                    index,
                    error="дочерний процесс завершился аварийно — запись пропущена "
                          "(возможен сбой в библиотеке или нехватка памяти)",
                )
                account(index, results[index])
            pending.clear()
            if cancelled:
                break
            if next_index >= total:
                break
            if progress:
                progress(done / total, "Рабочий процесс упал — перезапуск пула…")

    if progress:
        progress(1.0 if done >= total and not cancelled else done / max(1, total),
                 "Остановлено" if cancelled else "Пакет завершён")
    return BatchResult(results, cancelled, workers)
