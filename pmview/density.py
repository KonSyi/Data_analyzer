"""Двухцветная интерферометрия: N_e и изменение длины пути dL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.constants import physical_constants, pi

from . import config

R_E = physical_constants["classical electron radius"][0]  # м


@dataclass
class DensityResult:
    t: np.ndarray
    dphi1: np.ndarray
    dphi2: np.ndarray
    Ne: np.ndarray
    dL: np.ndarray
    fs: float
    lambda1: float
    lambda2: float
    params: config.DensityParams
    summary: dict[str, Any] = field(default_factory=dict)
    source1: str = ""
    source2: str = ""
    channel1: str | None = None
    channel2: str | None = None


def two_color_interferometry(dphi1, dphi2, lambda1, lambda2):
    """Возвращает (N_e, dL) в м⁻² и м по фазам двух длин волн."""
    if lambda1 <= 0 or lambda2 <= 0 or lambda1 == lambda2:
        raise ValueError("Длины волн должны быть положительными и различными.")
    p1 = lambda1 * np.asarray(dphi1, dtype=float)
    p2 = lambda2 * np.asarray(dphi2, dtype=float)
    denom = (lambda2 - lambda1) * (lambda2 + lambda1)
    Ne = (p1 - p2) / (R_E * denom)
    dL = (lambda2 ** 2 * p1 - lambda1 ** 2 * p2) / (2 * pi * denom)
    return Ne, dL


def _fs_from_t(t: np.ndarray, fallback: float | None) -> float:
    if fallback and fallback > 0:
        return float(fallback)
    if t.size > 1:
        dt = float(np.median(np.diff(t)))
        if dt > 0:
            return 1.0 / dt
    raise ValueError("не удалось определить частоту дискретизации фазы")


def common_grid(t1, p1, t2, p2, fs_hint: float | None = None):
    """Общая равномерная сетка на пересечении времён двух записей."""
    t1 = np.asarray(t1, dtype=float)
    t2 = np.asarray(t2, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    start = max(float(t1[0]), float(t2[0]))
    end = min(float(t1[-1]), float(t2[-1]))
    if not end > start:
        raise ValueError(
            "у записей нет общего интервала времени — проверьте окна/начало отсчёта"
        )
    fs1 = _fs_from_t(t1, fs_hint)
    fs2 = _fs_from_t(t2, fs_hint)
    fs = min(fs1, fs2)
    n = int(np.floor((end - start) * fs)) + 1
    if n < 8:
        raise ValueError("общий интервал слишком короткий для расчёта")
    t = start + np.arange(n) / fs
    a = np.interp(t, t1, p1)
    b = np.interp(t, t2, p2)
    return t, a, b, fs


def _reference_fit(t: np.ndarray, p: np.ndarray,
                   params: config.DensityParams) -> tuple[float, float, float]:
    """Постоянная и линейный тренд фазы по опорному окну.

    Возвращает ``(offset, slope, t_ref)``; фаза исправляется как
    ``p - offset - slope * (t - t_ref)``. Если тренд выключен, наклон равен
    нулю, а offset — среднее фазы в окне (или медиана записи). Тренд
    оценивается по участку без плазмы и вычитается из всей записи, поэтому
    Ne и dL не накапливают медленный уход фазы от неточной несущей.
    """
    mode = params.ref_mode
    if mode == "none":
        return 0.0, 0.0, 0.0
    if mode == "median":
        return float(np.median(p)), 0.0, 0.0
    mask = (t >= float(params.ref_start)) & (t <= float(params.ref_end))
    if int(np.count_nonzero(mask)) < 3:
        raise ValueError(
            "в окне привязки меньше трёх отсчётов — выберите окно шире"
        )
    t_ref = float(np.mean(t[mask]))
    if not params.detrend:
        return float(np.mean(p[mask])), 0.0, t_ref
    slope, offset = np.polyfit(t[mask] - t_ref, p[mask], 1)
    return float(offset), float(slope), t_ref


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size <= window:
        return values
    kernel = np.ones(int(window), dtype=float) / float(window)
    return np.convolve(values, kernel, mode="same")


def compute(d1: dict[str, Any], d2: dict[str, Any],
            params: config.DensityParams) -> DensityResult:
    """Считает N_e и dL по двум загруженным фазовым записям.

    d1/d2 должны содержать t, phase (и по желанию fs, channel, fc, source).
    """
    params.validate()
    t1 = np.asarray(d1["t"], dtype=float)
    p1 = np.asarray(d1["phase"], dtype=float)
    t2 = np.asarray(d2["t"], dtype=float)
    p2 = np.asarray(d2["phase"], dtype=float)
    fs_hint = None
    fs1 = d1.get("fs") or (d1.get("meta") or {}).get("fs")
    fs2 = d2.get("fs") or (d2.get("meta") or {}).get("fs")
    if fs1 and fs2:
        fs_hint = float(min(fs1, fs2))
    t, p1, p2, fs = common_grid(t1, p1, t2, p2, fs_hint)

    ref1, slope1, t_ref1 = _reference_fit(t, p1, params)
    ref2, slope2, t_ref2 = _reference_fit(t, p2, params)
    p1 = ((p1 - ref1 - slope1 * (t - t_ref1))
          * float(params.gain1) * float(params.sign1))
    p2 = ((p2 - ref2 - slope2 * (t - t_ref2))
          * float(params.gain2) * float(params.sign2))

    lambda1 = float(params.lambda1_nm) * 1e-9
    lambda2 = float(params.lambda2_nm) * 1e-9
    Ne, dL = two_color_interferometry(p1, p2, lambda1, lambda2)
    if params.smooth and int(params.smooth) > 1:
        Ne = _smooth(Ne, int(params.smooth))
        dL = _smooth(dL, int(params.smooth))

    i_min = int(np.argmin(Ne))
    i_max = int(np.argmax(Ne))
    term = lambda1 * p1 - lambda2 * p2
    scale = lambda1 * float(np.std(p1)) + lambda2 * float(np.std(p2))
    ne_contrast = float(np.std(term) / scale) if scale > 0 else 0.0
    summary = {
        "n": int(t.size),
        "fs": float(fs),
        "duration": float(t[-1] - t[0]),
        "t_start": float(t[0]),
        "t_end": float(t[-1]),
        "lambda1_nm": float(params.lambda1_nm),
        "lambda2_nm": float(params.lambda2_nm),
        "ne_mean": float(np.mean(Ne)),
        "ne_std": float(np.std(Ne)),
        "ne_min": float(Ne[i_min]),
        "ne_max": float(Ne[i_max]),
        "ne_min_t": float(t[i_min]),
        "ne_max_t": float(t[i_max]),
        "ne_ptp": float(np.ptp(Ne)),
        "dl_mean": float(np.mean(dL)),
        "dl_std": float(np.std(dL)),
        "dl_min": float(np.min(dL)),
        "dl_max": float(np.max(dL)),
        "dl_ptp": float(np.ptp(dL)),
        "dphi1_std": float(np.std(p1)),
        "dphi2_std": float(np.std(p2)),
        "corr": float(np.corrcoef(p1, p2)[0, 1]) if p1.size > 2 else 0.0,
        "ne_contrast": ne_contrast,
        "ref1": float(ref1),
        "ref2": float(ref2),
        "ref_mode": params.ref_mode,
        "ref_start": params.ref_start,
        "ref_end": params.ref_end,
        "detrend": bool(params.detrend),
        "ref_slope1": float(slope1),
        "ref_slope2": float(slope2),
        "ref_center": float(t_ref1),
        "smooth": int(params.smooth),
        "gain1": float(params.gain1),
        "gain2": float(params.gain2),
        "sign1": float(params.sign1),
        "sign2": float(params.sign2),
    }
    return DensityResult(t=t, dphi1=p1, dphi2=p2, Ne=Ne, dL=dL, fs=fs,
                         lambda1=lambda1, lambda2=lambda2, params=params,
                         summary=summary,
                         source1=str(d1.get("source", "")),
                         source2=str(d2.get("source", "")),
                         channel1=d1.get("channel"), channel2=d2.get("channel"))
