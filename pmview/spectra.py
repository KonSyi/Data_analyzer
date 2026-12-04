"""Спектры, огибающая и оценка несущей для больших записей."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.signal import welch

Progress = Callable[[float, str], None] | None


def _is_complex(x: np.ndarray) -> bool:
    if not np.iscomplexobj(x):
        return False
    return bool(np.any(np.imag(x)))


def estimate_carrier(x: np.ndarray, fs: float, nfft: int = 1 << 22) -> float:
    """Несущая по максимуму спектра куска записи (окно Ханна + парабола).

    Для комплексного сигнала возвращает частоту в диапазоне [-fs/2, fs/2),
    для вещественного — в [0, fs/2].
    """
    n = int(x.size)
    if n < 16:
        return 0.0
    nfft = int(min(nfft, n))
    nfft = 1 << int(np.log2(max(16, nfft)))
    start = (n - nfft) // 2
    seg = np.asarray(x[start:start + nfft])
    complex_input = _is_complex(seg)
    if complex_input:
        seg = seg.astype(np.complex128, copy=False)
        seg = seg - seg.mean()
        spec = np.abs(np.fft.fftshift(np.fft.fft(seg * np.hanning(nfft))))
        freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs))
    else:
        seg = seg.astype(np.float64, copy=False)
        seg = seg - seg.mean()
        spec = np.abs(np.fft.rfft(seg * np.hanning(nfft)))
        freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    if spec.size < 3 or not np.any(spec):
        return 0.0
    k = int(np.argmax(spec))
    freq = float(freqs[k])
    if 0 < k < spec.size - 1:
        a, b, c = float(spec[k - 1]), float(spec[k]), float(spec[k + 1])
        denom = a - 2.0 * b + c
        if denom != 0.0:
            delta = 0.5 * (a - c) / denom
            step = float(freqs[1] - freqs[0])
            freq += delta * step
    return freq


def welch_psd(x: np.ndarray, fs: float, nperseg: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Односторонний спектр мощности (дБ) для обзора полосы."""
    n = int(x.size)
    if n < 32:
        return np.zeros(1), np.full(1, -300.0)
    if nperseg is None:
        nperseg = min(1 << 15, max(256, n // 8))
    nperseg = int(min(nperseg, n))
    noverlap = nperseg // 2
    complex_input = _is_complex(x)
    data = np.asarray(x)
    if complex_input:
        data = data.astype(np.complex128, copy=False)
    else:
        data = data.astype(np.float64, copy=False)
    f, psd = welch(data, fs=fs, window="hann", nperseg=nperseg,
                   noverlap=noverlap, detrend="constant", scaling="density",
                   return_onesided=not complex_input)
    if complex_input:
        f = np.fft.fftshift(f)
        psd = np.fft.fftshift(psd)
    db = 10.0 * np.log10(np.maximum(psd, 1e-30))
    return f.astype(np.float32), db.astype(np.float32)


def envelope(x: np.ndarray, fs: float, t0: float = 0.0, bins: int = 4000):
    """Min/max/mean огибающая по бинам — для быстрой отрисовки всей записи."""
    n = int(x.size)
    if n == 0:
        empty = np.zeros(0)
        return empty, empty, empty, empty
    bins = int(min(max(1, bins), n))
    edges = np.linspace(0, n, bins + 1).astype(np.int64)
    edges = np.unique(edges)
    if edges.size < 2:
        t = np.array([t0], dtype=float)
        v = np.asarray(x[:1], dtype=np.float64)
        return t, v, v, v
    starts = edges[:-1]
    lengths = np.diff(edges)
    data = np.asarray(x)
    if np.iscomplexobj(data):
        data = np.abs(data)
    else:
        data = data.astype(np.float32, copy=False)
    mn = np.minimum.reduceat(data, starts)
    mx = np.maximum.reduceat(data, starts)
    total = np.add.reduceat(data, starts)
    mean = total / np.maximum(lengths, 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    t = t0 + centers / fs
    return (t.astype(np.float64), np.asarray(mn, np.float32),
            np.asarray(mx, np.float32), np.asarray(mean, np.float32))


def signal_stats(x: np.ndarray) -> dict[str, float]:
    """Быстрая статистика записи (для карточки источника)."""
    data = np.asarray(x)
    if np.iscomplexobj(data):
        data = np.abs(data)
    n = int(data.size)
    if n == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "rms": 0.0}
    step = max(1, n // 2_000_000)
    sample = np.asarray(data[::step], dtype=np.float64)
    return {
        "min": float(np.min(sample)),
        "max": float(np.max(sample)),
        "mean": float(np.mean(sample)),
        "std": float(np.std(sample)),
        "rms": float(np.sqrt(np.mean(sample ** 2))),
    }


def baseband_spectrum(z: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Спектр комплексной базы вокруг нуля: (f, дБ)."""
    z = np.asarray(z)
    n = int(z.size)
    if n < 16:
        return np.zeros(1), np.full(1, -300.0)
    window = np.hanning(n)
    spec = np.fft.fftshift(np.fft.fft(z * window))
    f = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
    ref = max(float(np.median(np.abs(z))), 1e-12)
    db = 20.0 * np.log10(np.maximum(np.abs(spec) / (n / 2.0), 1e-300) / ref)
    return f.astype(np.float32), db.astype(np.float32)
