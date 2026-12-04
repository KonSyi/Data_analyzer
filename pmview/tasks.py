"""Сценарии расчёта, которые выполняются в рабочем потоке интерфейса.

Каждый сценарий сам сохраняет результат в Results/ и добавляет карточку в
индекс, поэтому прерванный пакетный расчёт не теряет уже готовые файлы.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import config, demod, density, plotting, rawdata, store
from .errors import Cancelled, check_stop

Progress = Callable[[float, str], None] | None
Stop = Callable[[], bool] | None


def _sub_progress(progress: Progress, lo: float, hi: float, prefix: str = "") -> Callable:
    if progress is None:
        return lambda frac, msg: None

    def cb(frac: float, msg: str) -> None:
        frac = max(0.0, min(1.0, float(frac)))
        progress(lo + (hi - lo) * frac, prefix + msg)

    return cb


def prepare_and_preview(path: Path, fs_hint: float | None, cache_dir: Path,
                        progress: Progress = None, stop: Stop = None):
    info = rawdata.prepare(path, fs_hint, cache_dir,
                           progress=_sub_progress(progress, 0.0, 0.7), stop=stop)
    check_stop(stop)
    preview = rawdata.build_preview(info, cache_dir,
                                    progress=_sub_progress(progress, 0.7, 1.0),
                                    stop=stop)
    return info, preview


def prepare_all(records: list[rawdata.RecordInfo], cache_dir: Path,
                fs_hint: float | None, progress: Progress = None,
                stop: Stop = None) -> dict[str, Any]:
    total = max(1, len(records))
    done: list[rawdata.RecordInfo] = []
    errors: list[tuple[str, str]] = []
    for i, info in enumerate(records):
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


def _phase_data(result: demod.PhaseResult, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "t": result.t,
        "phase": result.phase,
        "phase_raw": result.phase_raw,
        "amp": result.amp,
        "fs": result.fs,
        "fc": result.fc_fine,
        "meta": meta,
        "channel": result.channel,
        "summary": result.metrics,
    }


def _save_phase(info: rawdata.RecordInfo, result: demod.PhaseResult,
                store_: store.ResultsStore) -> dict[str, Any]:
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
            "fc": float(result.fc_fine),
            "fc_coarse": float(result.fc),
            "fs": float(result.fs),
            "n": int(result.phase.size),
            "band": float(result.params.band),
            "low": float(result.params.low),
            "order": int(result.params.order),
        }
        entry = writer.finish(summary=result.metrics, resolved=resolved)
        store_.add(entry)
        return entry
    except BaseException:
        writer.abort()
        raise


def demod_one(info: rawdata.RecordInfo, params: config.DemodParams,
              cache_dir: Path, store_: store.ResultsStore,
              progress: Progress = None, stop: Stop = None,
              save: bool = True) -> dict[str, Any]:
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
        entry = _save_phase(info, result, store_)
    progress and progress(1.0, "Готово")
    return {"entry": entry, "result": result, "data": data,
            "baseband": baseband, "preview_fc": fc}


def demod_many(records: list[rawdata.RecordInfo], params: config.DemodParams,
               cache_dir: Path, store_: store.ResultsStore,
               progress: Progress = None, stop: Stop = None) -> dict[str, Any]:
    total = max(1, len(records))
    outcomes: list[dict[str, Any]] = []
    errors: list[tuple[str, str]] = []
    for i, info in enumerate(records):
        check_stop(stop)
        try:
            outcome = demod_one(
                info, params, cache_dir, store_,
                progress=_sub_progress(progress, i / total, (i + 1) / total,
                                       prefix=f"[{i + 1}/{total}] {info.stem}: "),
                stop=stop)
            outcomes.append(outcome)
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            errors.append((info.path, str(exc)))
    progress and progress(1.0, "Пакет завершён")
    return {"outcomes": outcomes, "errors": errors}


def density_from_entries(entry1: dict[str, Any], entry2: dict[str, Any],
                         params: config.DensityParams, store_: store.ResultsStore,
                         progress: Progress = None, stop: Stop = None) -> dict[str, Any]:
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
