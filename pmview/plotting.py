"""Отчётные графики matplotlib (без pyplot — можно строить в рабочем потоке)."""

from __future__ import annotations

from typing import Any

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.signal import welch

matplotlib.use("Agg", force=True)
matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.unicode_minus": True,
})

BLUE = "#2563eb"
GRAY = "#94a3b8"
CRIMSON = "#dc2626"
TEAL = "#0d9488"
AMBER = "#d97706"


def _new_figure(nrows: int, figsize=(11.0, 8.6)) -> tuple[Figure, np.ndarray]:
    fig = Figure(figsize=figsize, layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, 1)
    return fig, np.atleast_1d(axes)


def _ms(t: np.ndarray) -> np.ndarray:
    return np.asarray(t, dtype=float) * 1e3


def _metric_text(fc: float | None, fs: float | None, n: int | None,
                 extra: str = "") -> str:
    lines = []
    if fc:
        lines.append(f"f₀ = {fc / 1e6:.6f} МГц")
    if fs:
        lines.append(f"fф = {fs / 1e3:.3f} кГц, N = {n or 0}")
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def phase_figure(data: dict[str, Any], entry: dict[str, Any]) -> Figure:
    t = np.asarray(data["t"], dtype=float)
    phase = np.asarray(data["phase"], dtype=float)
    phase_raw = data.get("phase_raw")
    amp = data.get("amp")
    fs = float(data.get("fs") or 0.0)
    meta = data.get("meta") or {}
    metrics = meta.get("metrics") or entry.get("summary") or {}
    channel = data.get("channel") or entry.get("channel") or ""
    shot = entry.get("shot") or ""

    fig, axes = _new_figure(3, (11.0, 8.8))
    ax = axes[0]
    if phase_raw is not None:
        ax.plot(_ms(t), np.asarray(phase_raw), color=GRAY, lw=0.8, label="до фильтра")
    ax.plot(_ms(t), phase, color=BLUE, lw=1.2, label="после фильтра")
    ax.set_ylabel("Фаза, рад")
    ax.legend(loc="upper right")
    ax.set_title(f"Восстановленная фаза · {channel} · {shot}")
    ax.text(0.01, 0.97, _metric_text(
        float(data.get("fc") or 0.0), fs, phase.size,
        f"СКО = {np.std(phase):.4g} рад"),
        transform=ax.transAxes, va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.9))

    ax = axes[1]
    if amp is not None:
        amp = np.asarray(amp, dtype=float)
        ax.plot(_ms(t), amp, color=TEAL, lw=0.9)
        ax.set_ylabel("Амплитуда, В")
        ax.set_title("Огибающая")
        if amp.size > 20:
            lo, hi = np.percentile(amp, [1, 99])
            pad = max((hi - lo) * 0.35, 1e-12)
            ax.set_ylim(lo - pad, hi + pad)
        mod = np.std(amp) / np.mean(amp) if np.mean(amp) else 0.0
        ax.text(0.01, 0.97, f"средняя {np.mean(amp):.4g}, модуляция {mod * 100:.2f} %",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.9))
    else:
        ax.set_title("Огибающая недоступна")
    ax.set_xlabel("Время, мс")

    ax = axes[2]
    if fs > 0 and phase.size >= 32:
        nper = int(min(4096, phase.size))
        f, pxx = welch(phase, fs=fs, nperseg=nper, noverlap=nper // 2)
        ax.semilogy(f[1:], np.maximum(pxx[1:], 1e-30), color="#334155", lw=0.8)
        band = float(metrics.get("band") or 0.0)
        low = float(metrics.get("low") or 0.0)
        if low > 0:
            ax.axvline(low, color=AMBER, ls="--", lw=0.8)
            ax.text(low, 0.95, " нижняя", transform=ax.get_xaxis_transform(),
                    color=AMBER, fontsize=7, va="top")
        if band > 0:
            ax.axvline(band, color=CRIMSON, ls="--", lw=0.8)
            ax.text(band, 0.95, " полоса", transform=ax.get_xaxis_transform(),
                    color=CRIMSON, fontsize=7, va="top")
        ax.set_title("Спектр фазы")
        ax.set_xlabel("Частота, Гц")
        ax.set_ylabel("рад²/Гц")
    else:
        ax.set_title("Спектр фазы недоступен")
        ax.set_xlabel("Частота, Гц")
    fig.text(0.995, 0.002, f"PMViewer · {entry.get('id', '')}",
             ha="right", va="bottom", fontsize=6.5, color="#64748b")
    return fig


def density_figure(data: dict[str, Any], entry: dict[str, Any]) -> Figure:
    t = np.asarray(data["t"], dtype=float)
    ne = np.asarray(data["Ne"], dtype=float)
    dl = np.asarray(data["dL"], dtype=float)
    p1 = np.asarray(data["dphi1"], dtype=float)
    p2 = np.asarray(data["dphi2"], dtype=float)
    summary = data.get("summary") or entry.get("summary") or {}
    params = data.get("params") or {}
    detrend = bool(summary.get("detrend") or params.get("detrend"))
    l1 = float(data.get("lambda1") or 0.0) * 1e9
    l2 = float(data.get("lambda2") or 0.0) * 1e9
    channels = entry.get("channels") or []
    ch1 = channels[0] if len(channels) > 0 else "A"
    ch2 = channels[1] if len(channels) > 1 else "B"

    fig, axes = _new_figure(3, (11.0, 9.2))
    ax = axes[0]
    ax.plot(_ms(t), ne * 1e-17, color=CRIMSON, lw=0.9)
    ax.axhline(0, color="k", lw=0.5, alpha=0.4)
    ax.set_ylabel("N$_e$, 10$^{17}$ м$^{-2}$")
    ax.set_title(f"Плотность электронов · {ch1} {l1:.0f} нм + {ch2} {l2:.2f} нм")
    ax.text(0.01, 0.97,
            f"среднее {np.mean(ne) * 1e-17:+.3f}\nСКО {np.std(ne) * 1e-17:.3f}\n"
            f"размах {np.ptp(ne) * 1e-17:.2f}"
            + ("\nтренд по окну снят" if detrend else ""),
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.9))

    ax = axes[1]
    ax.plot(_ms(t), dl * 1e9, color=TEAL, lw=0.9)
    ax.set_ylabel("dL, нм")
    ax.set_title("Изменение длины пути (общий дрейф)")
    ax.text(0.01, 0.97, f"СКО {np.std(dl) * 1e9:.3f} нм\nразмах {np.ptp(dl) * 1e9:.2f} нм",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.9))

    ax = axes[2]
    ax.plot(_ms(t), p1, color=BLUE, lw=0.9, label=f"φ {ch1}")
    ax.plot(_ms(t), p2, color=AMBER, lw=0.9, label=f"φ {ch2}")
    ax.axhline(0, color="k", lw=0.5, alpha=0.4)
    ax.set_xlabel("Время, мс")
    ax.set_ylabel("Фаза, рад")
    ax.set_title("Фазы каналов после привязки"
                 + (" и снятия тренда" if detrend else ""))
    ax.legend(loc="upper right")

    ref_start = summary.get("ref_start")
    ref_end = summary.get("ref_end")
    if params.get("ref_mode", summary.get("ref_mode")) == "window" and \
            ref_start is not None and ref_end is not None:
        for ax_ in axes:
            ax_.axvspan(float(ref_start) * 1e3, float(ref_end) * 1e3,
                        color=AMBER, alpha=0.10, lw=0)
        axes[2].text(float(ref_start) * 1e3, 0.03, " опорное окно",
                     transform=axes[2].get_xaxis_transform(),
                     color=AMBER, fontsize=7, va="bottom")
    fig.text(0.995, 0.002, f"PMViewer · {entry.get('id', '')}",
             ha="right", va="bottom", fontsize=6.5, color="#64748b")
    return fig
