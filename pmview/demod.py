"""Демодуляция: перенос к нулю, децимация, фильтрация фазы.

Тяжёлая операция — один раз перемножить 16 млн отсчётов с комплексной
экспонентой и проредить до ~2,4 МГц (≈15 тыс. отсчётов). Результат кладётся
в cache/bb. Дальше любая смена полосы/фильтра — это децимация 15 тыс.
отсчётов и sosfiltfilt, то есть доли секунды.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from . import config, rawdata
from .errors import check_stop

Progress = Callable[[float, str], None] | None
Stop = Callable[[], bool] | None

FS_MID_MIN = 1.6e6       # ниже этой частоты базу не прореживаем
MIX_CHUNK = 1 << 22      # отсчётов за один кусок при переносе
BB_VERSION = 2


@dataclass
class BasebandInfo:
    z: np.ndarray
    fs: float
    fc: float
    fc_fine: float
    fs_orig: float
    t0: float
    n_raw: int
    decimation: int
    resid_hz: float = 0.0
    cache_path: str | None = None

    @property
    def duration(self) -> float:
        return self.z.size / self.fs


@dataclass
class PhaseResult:
    t: np.ndarray
    phase: np.ndarray
    phase_raw: np.ndarray
    amp: np.ndarray
    fs: float
    fs_orig: float
    fc: float
    fc_fine: float
    t0: float
    params: config.DemodParams
    source: str
    channel: str | None
    shot: str
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def carrier(self) -> float:
        """Несущая, с которой получен результат.

        В ручном режиме — ровно заданное пользователем значение: расчёт не
        подменяет его уточнённой по наклону фазы оценкой. В авторежиме —
        уточнённая оценка. Сама оценка всегда доступна в :attr:`fc_fine`.
        """
        if self.params.fc_mode == "manual" and self.params.fc:
            return float(self.params.fc)
        return float(self.fc_fine)


def _bb_cache_path(info: rawdata.RecordInfo, fc: float, decimation: int,
                   cache_dir: Path) -> Path:
    base_stem = rawdata.cache_paths(Path(info.path), cache_dir)[0].stem
    return Path(cache_dir) / "bb" / f"{base_stem}__fc{int(round(fc))}__d{decimation}.npz"


def _decimation_to(fs: float, target: float) -> int:
    """Наибольшая степень двойки, при которой частота остаётся >= target."""
    d = 1
    while fs / (d * 2) >= target:
        d *= 2
    return d


def build_baseband(info: rawdata.RecordInfo, fc: float, cache_dir: Path,
                   progress: Progress = None, stop: Stop = None,
                   force: bool = False) -> BasebandInfo:
    """Перенос на нулевую частоту и кэширование комплексной базы."""
    fs = float(info.fs or 0.0)
    if fs <= 0:
        raise ValueError("частота дискретизации не определена")
    decimation = _decimation_to(fs, FS_MID_MIN)
    bb_path = _bb_cache_path(info, fc, decimation, cache_dir)
    if bb_path.exists() and not force:
        try:
            with np.load(bb_path, allow_pickle=False) as d:
                if (int(d["version"]) == BB_VERSION
                        and int(d["source_size"]) == info.source_size
                        and abs(float(d["source_mtime"]) - info.source_mtime) < 1e-6):
                    return BasebandInfo(
                        z=d["z"].astype(np.complex64),
                        fs=float(d["fs"]),
                        fc=float(d["fc"]),
                        fc_fine=float(d["fc_fine"]),
                        fs_orig=float(d["fs_orig"]),
                        t0=float(d["t0"]),
                        n_raw=int(d["n_raw"]),
                        decimation=int(d["decimation"]),
                        resid_hz=float(d["resid_hz"]),
                        cache_path=str(bb_path),
                    )
        except (OSError, KeyError, ValueError):
            pass

    x = rawdata.open_signal(info)
    n = int(x.size)
    if progress:
        progress(0.05, "Перенос на нулевую частоту …")
    complex_input = bool(np.iscomplexobj(x))
    if complex_input or fc == 0.0:
        z = np.asarray(x, dtype=np.complex64).copy()
    else:
        z = np.empty(n, dtype=np.complex64)
        for start in range(0, n, MIX_CHUNK):
            end = min(n, start + MIX_CHUNK)
            idx = np.arange(start, end)
            z[start:end] = x[start:end] * np.exp(-2j * np.pi * fc * idx / fs)
            check_stop(stop)
            if progress:
                progress(0.05 + 0.55 * end / n, "Перенос на нулевую частоту …")
    if progress:
        progress(0.62, f"Децимация ×{decimation} …")
    remaining = decimation
    fs_mid = fs
    while remaining > 1:
        factor = min(32, remaining)
        z = resample_poly(z, 1, factor)
        fs_mid /= factor
        remaining //= factor
        check_stop(stop)
    z = np.asarray(z, dtype=np.complex64)
    fs_mid = float(fs / decimation)

    # Остаток несущей по наклону развёрнутой фазы (уточняет оценку по спектру).
    if progress:
        progress(0.85, "Уточнение несущей …")
    resid_hz = 0.0
    if z.size > 32:
        phase = np.unwrap(np.angle(z))
        edge = max(1, z.size // 100)
        p = phase[edge:-edge] if z.size > 3 * edge else phase
        t = np.arange(p.size) / fs_mid
        if p.size > 8:
            resid_hz = float(np.polyfit(t, p, 1)[0] / (2.0 * np.pi))
    fc_fine = float(fc + resid_hz)

    if progress:
        progress(0.92, "Сохранение базы …")
    bb_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = bb_path.with_name(f"{bb_path.stem}.{os.getpid()}.tmp.npz")
    np.savez(
        tmp,
        version=np.int64(BB_VERSION),
        source_size=np.int64(info.source_size),
        source_mtime=np.float64(info.source_mtime),
        z=z,
        fs=np.float64(fs_mid),
        fc=np.float64(fc),
        fc_fine=np.float64(fc_fine),
        fs_orig=np.float64(fs),
        t0=np.float64(info.t0),
        n_raw=np.int64(info.n),
        decimation=np.int64(decimation),
        resid_hz=np.float64(resid_hz),
    )
    os.replace(tmp, bb_path)
    if progress:
        progress(1.0, "База готова")
    return BasebandInfo(z=z, fs=fs_mid, fc=float(fc), fc_fine=fc_fine,
                        fs_orig=fs, t0=float(info.t0), n_raw=int(info.n),
                        decimation=decimation, resid_hz=resid_hz,
                        cache_path=str(bb_path))


def _crop_indices(baseband: BasebandInfo, params: config.DemodParams) -> tuple[int, int]:
    n = baseband.z.size
    fs = baseband.fs
    i0, i1 = 0, n
    if params.crop_start is not None:
        i0 = int(np.ceil((params.crop_start - baseband.t0) * fs))
    if params.crop_end is not None:
        i1 = int(np.floor((params.crop_end - baseband.t0) * fs)) + 1
    i0 = max(0, min(n, i0))
    i1 = max(0, min(n, i1))
    if i1 - i0 < 32:
        raise ValueError(
            "в выбранном окне слишком мало отсчётов — расширьте окно анализа"
        )
    return i0, i1


def demodulate(baseband: BasebandInfo, params: config.DemodParams,
               source: str = "", channel: str | None = None, shot: str = "",
               progress: Progress = None, stop: Stop = None) -> PhaseResult:
    """Фаза из комплексной базы с выбранной полосой и фильтром."""
    params.validate()
    i0, i1 = _crop_indices(baseband, params)
    z = baseband.z[i0:i1]
    target = max(1000.0, float(params.band) * float(params.oversample))
    fs_phase = baseband.fs
    while fs_phase > 1.02 * target:
        factor = min(32, int(fs_phase // target))
        if factor < 2:
            break
        z = resample_poly(z, 1, factor)
        fs_phase /= factor
        check_stop(stop)
    fs_phase = float(fs_phase)
    if z.size < 16:
        raise ValueError("после децимации осталось меньше 16 отсчётов — увеличьте полосу")
    if progress:
        progress(0.35, "Фаза и амплитуда …")

    t = baseband.t0 + i0 / baseband.fs + np.arange(z.size) / fs_phase
    phase_raw = np.unwrap(np.angle(z)).astype(np.float64)
    amp = np.abs(z).astype(np.float64)
    phase_raw -= float(np.median(phase_raw))
    trend_hz = 0.0
    if params.detrend and phase_raw.size > 8:
        tc = t - t[0]
        coef = np.polyfit(tc, phase_raw, 1)
        trend_hz = float(coef[0] / (2.0 * np.pi))
        phase_raw -= np.polyval(coef, tc)

    high = min(0.9 * params.band, 0.49 * fs_phase)
    if high <= 0:
        raise ValueError("полоса фильтра не помещается в частоту дискретизации фазы")
    if params.low > 0:
        if params.low >= high:
            raise ValueError("нижняя граница полосы должна быть ниже верхней")
        sos = butter(int(params.order), [float(params.low), high],
                     btype="band", fs=fs_phase, output="sos")
    else:
        sos = butter(int(params.order), high, btype="low", fs=fs_phase, output="sos")
    if progress:
        progress(0.6, "Полосовая фильтрация фазы …")
    if phase_raw.size > 3 * (2 * len(sos) + 1):
        try:
            phase = sosfiltfilt(sos, phase_raw)
        except ValueError:
            phase = phase_raw.copy()
    else:
        phase = phase_raw.copy()
    # ФНЧ/полосовой фильтр на короткой записи оставляет постоянную составляющую
    # (нижняя граница 10 Гц ≪ 1/длительность). Фаза определена с точностью до
    # константы, поэтому центрируем — это не меняет ни форму, ни N_e (окно
    # привязки вычитается отдельно).
    phase = (params.sign * (phase - float(np.median(phase)))).astype(np.float64)
    phase_raw = (params.sign * phase_raw).astype(np.float64)

    metrics = {
        "n": int(phase.size),
        "fs": fs_phase,
        "duration": float(phase.size / fs_phase),
        "phase_std": float(np.std(phase)),
        "phase_ptp": float(np.ptp(phase)),
        "phase_raw_std": float(np.std(phase_raw)),
        "amp_mean": float(np.mean(amp)),
        "amp_std": float(np.std(amp)),
        "amp_mod": float(np.std(amp) / np.mean(amp)) if np.mean(amp) else 0.0,
        "trend_hz": trend_hz,
        "fc": float(baseband.fc),
        "fc_fine": float(baseband.fc_fine),
        "band": float(params.band),
        "low": float(params.low),
        "order": int(params.order),
        "oversample": float(params.oversample),
        "fs_orig": float(baseband.fs_orig),
        "baseband_fs": float(baseband.fs),
        "decimation": int(baseband.decimation),
        "crop": [params.crop_start, params.crop_end],
        "sign": float(params.sign),
        "detrend": bool(params.detrend),
        "t0": float(baseband.t0),
        "source": source,
        "channel": channel,
        "shot": shot,
    }
    if progress:
        progress(0.9, "Готово")
    return PhaseResult(t=t, phase=phase, phase_raw=phase_raw, amp=amp,
                       fs=fs_phase, fs_orig=float(baseband.fs_orig),
                       fc=float(baseband.fc), fc_fine=float(baseband.fc_fine),
                       t0=float(baseband.t0), params=params, source=source,
                       channel=channel, shot=shot, metrics=metrics)


def phase_meta(result: PhaseResult) -> dict[str, Any]:
    meta = {
        "kind": "demod",
        "version": 1,
        "source": result.source,
        "channel": result.channel,
        "shot": result.shot,
        "params": result.params.to_dict(),
        "metrics": result.metrics,
        "fs": result.fs,
        "fc": result.fc,
        "fc_fine": result.fc_fine,
        "t0": result.t0,
        "created": None,
    }
    return meta


def load_phase_npz(path: Path) -> dict[str, Any]:
    """Читает phase.npz приложения или старый файл demod_phase_real.py."""
    with np.load(path, allow_pickle=False) as d:
        out: dict[str, Any] = {k: d[k].copy() for k in d.files}
    if "meta" in out:
        try:
            out["meta"] = json.loads(str(out["meta"]))
        except ValueError:
            out.pop("meta", None)
    if "phase" not in out:
        raise KeyError(f"{Path(path).name}: нет массива phase")
    if "t" not in out:
        fs = float(out.get("fs", 0.0))
        if fs <= 0:
            raise KeyError(f"{Path(path).name}: нет ни t, ни fs")
        out["t"] = np.arange(out["phase"].size) / fs
    out["t"] = np.asarray(out["t"], dtype=np.float64)
    out["phase"] = np.asarray(out["phase"], dtype=np.float64)
    if "phase_raw" in out:
        out["phase_raw"] = np.asarray(out["phase_raw"], dtype=np.float64)
    if "amp" in out:
        out["amp"] = np.asarray(out["amp"], dtype=np.float64)
    return out
