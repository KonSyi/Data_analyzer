"""Сценарии расчёта, которые выполняются в рабочем потоке интерфейса.

Каждый сценарий сам сохраняет результат в Results/ и добавляет карточку в
индекс, поэтому прерванный пакетный расчёт не теряет уже готовые файлы.

Пакетные сценарии (``prepare_all``, ``demod_many``) при ``workers > 1``
считают записи в нескольких процессах: один процесс — одна запись. Сбой
дочернего процесса не роняет программу, а превращается в ошибку по записи;
отмена передаётся детям через общий Event из :mod:`pmview.batch`.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import batch, config, demod, density, rawdata, store
from .errors import Cancelled, check_stop

Progress = Callable[[float, str], None] | None
Stop = Callable[[], bool] | None

#: Во сколько раз пик памяти при разборе текстовой записи больше файла
#: (текст в pandas + float32-массив + фильтры). Оценка намеренно с запасом.
TEXT_PEAK_FACTOR = 2.5
PEAK_BASE_BYTES = 300 * 1024 * 1024
CACHE_PEAK_BYTES = 420 * 1024 * 1024


# ---------------------------------------------------------------------------
# Вспомогательное
# ---------------------------------------------------------------------------
def _sub_progress(progress: Progress, lo: float, hi: float, prefix: str = "") -> Callable:
    if progress is None:
        return lambda frac, msg: None

    def cb(frac: float, msg: str) -> None:
        frac = max(0.0, min(1.0, float(frac)))
        progress(lo + (hi - lo) * frac, prefix + msg)

    return cb


def _ready_records(records: list[rawdata.RecordInfo]
                   ) -> tuple[list[rawdata.RecordInfo], list[tuple[str, str]]]:
    """Отделить записи, которые нельзя считать прямо сейчас."""
    ready: list[rawdata.RecordInfo] = []
    errors: list[tuple[str, str]] = []
    for info in records:
        if info.error:
            errors.append((info.path, info.error))
        elif info.writing:
            errors.append((info.path, "файл ещё дописывается — повторите позже"))
        else:
            ready.append(info)
    return ready, errors


def _peak_bytes(records: list[rawdata.RecordInfo]) -> float:
    """Оценка пиковой памяти на один процесс (по худшей записи)."""
    text_sizes = [r.source_size for r in records if r.source_size and not r.cached]
    if not text_sizes:
        return CACHE_PEAK_BYTES
    return max(text_sizes) * TEXT_PEAK_FACTOR + PEAK_BASE_BYTES


def plan_workers(records: list[rawdata.RecordInfo], requested: int) -> int:
    """Сколько процессов реально можно запустить для этих записей."""
    ready = [r for r in records if not r.error and not r.writing]
    if len(ready) < 2:
        return 1
    return batch.safe_workers(requested, _peak_bytes(ready))


def select_new_records(records: list[rawdata.RecordInfo],
                       store_: store.ResultsStore) -> list[rawdata.RecordInfo]:
    """Записи, для которых ещё нет сохранённого фазового расчёта."""
    processed = store_.processed_sources(kind="demod")
    fresh: list[rawdata.RecordInfo] = []
    for info in records:
        if info.error or info.writing:
            continue
        if store.norm_source(info.path) not in processed:
            fresh.append(info)
    return fresh


def scan_records(data_dir: Path, cache_dir: Path,
                 progress: Progress = None, stop: Stop = None) -> list[rawdata.RecordInfo]:
    """Прочитать папку данных (выполняется в фоновом потоке, не в GUI)."""
    return rawdata.scan_folder(data_dir, cache_dir, progress=progress, stop=stop)


# ---------------------------------------------------------------------------
# Подготовка кэша
# ---------------------------------------------------------------------------
def prepare_and_preview(path: Path, fs_hint: float | None, cache_dir: Path,
                        progress: Progress = None, stop: Stop = None):
    info = rawdata.prepare(path, fs_hint, cache_dir,
                           progress=_sub_progress(progress, 0.0, 0.7), stop=stop)
    check_stop(stop)
    preview = rawdata.build_preview(info, cache_dir,
                                    progress=_sub_progress(progress, 0.7, 1.0),
                                    stop=stop)
    return info, preview


def _prepare_worker(item) -> dict[str, Any]:
    """Одна запись в дочернем процессе: прочитать и построить кэш."""
    path, fs_hint, cache_dir = item
    try:
        info, _preview = prepare_and_preview(
            Path(path), fs_hint, Path(cache_dir), stop=batch.worker_stop())
        return {"ok": True, "record": info.to_dict()}
    except Cancelled:
        return {"cancelled": True}
    except Exception:  # noqa: BLE001 — traceback показываем пользователю
        return {"error": traceback.format_exc()}


def prepare_all(records: list[rawdata.RecordInfo], cache_dir: Path,
                fs_hint: float | None, progress: Progress = None,
                stop: Stop = None, workers: int = 1) -> dict[str, Any]:
    ready, errors = _ready_records(records)
    total = len(ready)
    if total == 0:
        return {"records": [], "errors": errors}

    used = plan_workers(ready, workers)
    if used > 1:
        outcome = batch.run_tasks(
            _prepare_worker,
            [(r.path, fs_hint, str(cache_dir)) for r in ready],
            used, progress=progress, stop=stop,
            labels=[r.stem for r in ready],
        )
        done: list[rawdata.RecordInfo] = []
        for info, result in zip(ready, outcome.results):
            if result.cancelled:
                continue
            if result.error is not None:
                errors.append((info.path, result.error))
                continue
            try:
                done.append(rawdata.RecordInfo.from_dict(result.value["record"]))
            except Exception:  # noqa: BLE001
                errors.append((info.path, traceback.format_exc()))
        if outcome.cancelled:
            raise Cancelled()
        progress and progress(1.0, f"Кэш готов: {len(done)} записей")
        return {"records": done, "errors": errors}

    done = []
    for i, info in enumerate(ready):
        check_stop(stop)
        try:
            new_info, _ = prepare_and_preview(
                Path(info.path), fs_hint, cache_dir,
                progress=_sub_progress(progress, i / total, (i + 1) / total,
                                       prefix=f"[{i + 1}/{total}] {info.stem}: "),
                stop=stop)
            done.append(new_info)
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 — один битый файл не должен ронять пакет
            errors.append((info.path, str(exc)))
    return {"records": done, "errors": errors}


# ---------------------------------------------------------------------------
# Демодуляция
# ---------------------------------------------------------------------------
def _phase_data(result: demod.PhaseResult, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "t": result.t,
        "phase": result.phase,
        "phase_raw": result.phase_raw,
        "amp": result.amp,
        "fs": result.fs,
        "fc": result.carrier,
        "meta": meta,
        "channel": result.channel,
        "summary": result.metrics,
    }


def _save_phase(info: rawdata.RecordInfo, result: demod.PhaseResult,
                store_: store.ResultsStore, add_index: bool = True) -> dict[str, Any]:
    from . import plotting

    meta = demod.phase_meta(result)
    data = _phase_data(result, meta)
    channels = [result.channel] if result.channel else []
    writer = store_.begin_run(
        kind="demod",
        label=result.channel or info.stem,
        params=result.params.to_dict(),
        source=str(info.path),
        channels=channels,
        shot=result.shot,
        channel=result.channel,
    )
    try:
        meta["created"] = writer.entry["created"]
        meta["id"] = writer.run_id
        writer.save_arrays(
            "phase.npz",
            t=result.t, phase=result.phase, phase_raw=result.phase_raw,
            amp=result.amp, fs=np.float64(result.fs), fc=np.float64(result.fc),
            fc_fine=np.float64(result.fc_fine), t0=np.float64(result.t0),
            meta=np.array(json.dumps(meta, ensure_ascii=False)),
        )
        writer.save_csv(
            "phase.csv",
            "t_ms,phase_rad,phase_raw_rad,amp_V",
            [result.t * 1e3, result.phase, result.phase_raw, result.amp],
        )
        fig = plotting.phase_figure(data, writer.entry)
        writer.save_figure(fig, "phase.png")
        resolved = {
            "fc": float(result.carrier),
            "fc_fine": float(result.fc_fine),
            "fc_coarse": float(result.fc),
            "fc_mode": result.params.fc_mode,
            "fs": float(result.fs),
            "n": int(result.phase.size),
            "band": float(result.params.band),
            "low": float(result.params.low),
            "order": int(result.params.order),
        }
        entry = writer.finish(summary=result.metrics, resolved=resolved)
        if add_index:
            store_.add(entry)
        return entry
    except BaseException:
        writer.abort()
        raise


def demod_one(info: rawdata.RecordInfo, params: config.DemodParams,
              cache_dir: Path, store_: store.ResultsStore,
              progress: Progress = None, stop: Stop = None,
              save: bool = True, add_index: bool = True) -> dict[str, Any]:
    params.validate()
    if not info.cached or not info.cache_npy or not Path(info.cache_npy).exists():
        progress and progress(0.0, f"Подготовка {info.file.name} …")
        info = rawdata.prepare(
            Path(info.path), params.fs or info.fs, cache_dir,
            progress=_sub_progress(progress, 0.0, 0.25), stop=stop)
        check_stop(stop)
    if params.fc_mode == "auto" and params.fc is None:
        preview = rawdata.build_preview(info, cache_dir,
                                        progress=_sub_progress(progress, 0.0, 0.2),
                                        stop=stop)
        fc = float(preview["fc"])
        progress and progress(0.2, f"Несущая по спектру: {fc / 1e6:.6f} МГц")
    else:
        fc = float(params.fc or 0.0)
        progress and progress(0.2, f"Несущая вручную: {fc / 1e6:.6f} МГц")
    check_stop(stop)
    baseband = demod.build_baseband(
        info, fc, cache_dir,
        progress=_sub_progress(progress, 0.2, 0.85), stop=stop)
    check_stop(stop)
    result = demod.demodulate(
        baseband, params, source=str(info.path), channel=info.channel,
        shot=info.shot, progress=_sub_progress(progress, 0.85, 0.95), stop=stop)
    meta = demod.phase_meta(result)
    data = _phase_data(result, meta)
    entry = None
    if save:
        progress and progress(0.96, "Сохранение результата …")
        entry = _save_phase(info, result, store_, add_index=add_index)
    progress and progress(1.0, "Готово")
    return {"entry": entry, "result": result, "data": data,
            "baseband": baseband, "preview_fc": fc}


def _demod_worker(item) -> dict[str, Any]:
    """Одна запись в дочернем процессе: демодуляция и сохранение файлов."""
    info, params, cache_dir, results_dir = item
    try:
        outcome = demod_one(
            info, params, Path(cache_dir), store.ResultsStore(Path(results_dir)),
            save=True, add_index=False, stop=batch.worker_stop())
        return {"ok": True, "entry": outcome["entry"]}
    except Cancelled:
        return {"cancelled": True}
    except Exception:  # noqa: BLE001 — traceback показываем пользователю
        return {"error": traceback.format_exc()}


def demod_many(records: list[rawdata.RecordInfo], params: config.DemodParams,
               cache_dir: Path, store_: store.ResultsStore,
               progress: Progress = None, stop: Stop = None,
               workers: int = 1) -> dict[str, Any]:
    ready, errors = _ready_records(records)
    total = len(ready)
    if total == 0:
        return {"outcomes": [], "errors": errors}

    used = plan_workers(ready, workers)
    if used > 1:

        def add_entry(result: batch.ItemResult) -> None:
            """Карточка пишется в индекс сразу, ещё до конца всего пакета."""
            if result.error is not None or result.cancelled or not result.value:
                return
            entry = (result.value or {}).get("entry")
            if entry is None:
                return
            try:
                store_.add(entry)
            except Exception:  # noqa: BLE001 — файлы уже сохранены, потеряем только карточку
                result.error = traceback.format_exc()

        outcome = batch.run_tasks(
            _demod_worker,
            [(r, params, str(cache_dir), str(store_.root)) for r in ready],
            used, progress=progress, stop=stop,
            labels=[r.stem for r in ready],
            on_result=add_entry,
        )
        outcomes: list[dict[str, Any]] = []
        for info, result in zip(ready, outcome.results):
            if result.cancelled:
                continue
            if result.error is not None:
                errors.append((info.path, result.error))
                continue
            entry = (result.value or {}).get("entry")
            if entry is None:
                errors.append((info.path, "пустой результат расчёта"))
                continue
            outcomes.append({"entry": entry})
        if outcome.cancelled:
            raise Cancelled()
        progress and progress(1.0, f"Пакет завершён: {len(outcomes)} расчётов")
        return {"outcomes": outcomes, "errors": errors}

    outcomes = []
    for i, info in enumerate(ready):
        check_stop(stop)
        try:
            outcome = demod_one(
                info, params, cache_dir, store_,
                progress=_sub_progress(progress, i / total, (i + 1) / total,
                                       prefix=f"[{i + 1}/{total}] {info.stem}: "),
                stop=stop)
            outcomes.append({"entry": outcome["entry"]})
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            errors.append((info.path, str(exc)))
    progress and progress(1.0, "Пакет завершён")
    return {"outcomes": outcomes, "errors": errors}


# ---------------------------------------------------------------------------
# Двухцветная плотность
# ---------------------------------------------------------------------------
def density_from_entries(entry1: dict[str, Any], entry2: dict[str, Any],
                         params: config.DensityParams, store_: store.ResultsStore,
                         progress: Progress = None, stop: Stop = None) -> dict[str, Any]:
    from . import plotting

    params.validate()
    progress and progress(0.1, "Загрузка фаз …")
    d1 = store_.load_phase(entry1)
    d2 = store_.load_phase(entry2)
    check_stop(stop)
    progress and progress(0.3, "Двухцветная интерферометрия …")
    result = density.compute(d1, d2, params)
    ch1 = entry1.get("channel") or (entry1.get("channels") or ["?"])[0]
    ch2 = entry2.get("channel") or (entry2.get("channels") or ["?"])[0]
    label = f"{ch1}_{ch2}"
    writer = store_.begin_run(
        kind="density",
        label=label,
        params=params.to_dict(),
        source=f"{entry1.get('source', '')} + {entry2.get('source', '')}",
        channels=[ch1, ch2],
        shot=entry1.get("shot") or entry2.get("shot") or "",
    )
    meta = {
        "version": 1,
        "params": params.to_dict(),
        "summary": result.summary,
        "channels": [ch1, ch2],
        "phase_runs": [entry1.get("id"), entry2.get("id")],
        "source1": entry1.get("source"),
        "source2": entry2.get("source"),
        "created": writer.entry["created"],
        "id": writer.run_id,
    }
    data = {
        "t": result.t, "dphi1": result.dphi1, "dphi2": result.dphi2,
        "Ne": result.Ne, "dL": result.dL, "lambda1": result.lambda1,
        "lambda2": result.lambda2, "fs": result.fs, "params": params.to_dict(),
        "summary": result.summary, "meta": meta,
    }
    try:
        progress and progress(0.6, "Сохранение результата …")
        writer.save_arrays(
            "density.npz",
            t=result.t, dphi1=result.dphi1, dphi2=result.dphi2,
            Ne=result.Ne, dL=result.dL,
            lambda1=np.float64(result.lambda1), lambda2=np.float64(result.lambda2),
            fs=np.float64(result.fs),
            meta=np.array(json.dumps(meta, ensure_ascii=False)),
        )
        writer.save_csv(
            "density.csv",
            "t_ms,dphi1_rad,dphi2_rad,Ne_m-2,dL_m",
            [result.t * 1e3, result.dphi1, result.dphi2, result.Ne, result.dL],
        )
        fig = plotting.density_figure(data, writer.entry)
        writer.save_figure(fig, "density.png")
        resolved = {
            "fs": float(result.fs),
            "n": int(result.t.size),
            "lambda1_nm": float(params.lambda1_nm),
            "lambda2_nm": float(params.lambda2_nm),
        }
        entry = writer.finish(summary=result.summary, resolved=resolved)
        store_.add(entry)
        progress and progress(1.0, "Готово")
        return {"entry": entry, "data": data, "result": result}
    except BaseException:
        writer.abort()
        raise


def import_legacy(data_dir: Path, store_: store.ResultsStore,
                  progress: Progress = None) -> int:
    progress and progress(0.2, "Поиск старых результатов …")
    count = store_.import_legacy(Path(data_dir))
    progress and progress(1.0, f"Импортировано: {count}")
    return count
