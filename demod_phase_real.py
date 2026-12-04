"""Фазовая демодуляция реальной записи.

Запуск:
    python demod_phase_real.py Data/C1_3_12_sborka_1_00000.csv
    python demod_phase_real.py record.npy --fs 800e6 --fc 100e6 --band 5000

Вход: .npy, .csv/.txt (один столбец отсчётов или два: время, сигнал), .wav.
Текстовая шапка файла (например, экспорт осциллографа LeCroy) пропускается
автоматически. Ключ --fs необязателен: для .wav частота берётся из заголовка,
для таблиц с двумя столбцами — из столбца времени. Сигнал может быть
вещественным (ВЧ) или комплексным (уже перенесённым).
Несущая оценивается по спектру и уточняется по наклону фазы; ключ --fc
задаёт стартовую точку.

Выход: <имя>.phase.npz (t, phase, fs) и <имя>.phase.png.
"""

from argparse import ArgumentParser
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt, welch


def _data_start(path: Path, delimiter: str | None) -> int:
    """Номер первой строки с числовыми данными: пропускаем текстовую шапку."""
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            try:
                float((line.split(delimiter) if delimiter else line.split())[0])
                return i
            except (ValueError, IndexError):
                continue
    raise ValueError(f"{path.name}: числовых данных не найдено")


def _fs_from_time(t: np.ndarray) -> float | None:
    """Частота дискретизации из столбца времени (LeCroy пишет t0 + i * dt)."""
    if t.size < 2:
        return None
    step = max(1, t.size // 100_000)          # проверка монотонности по выборке
    if not np.all(np.diff(t[::step]) > 0):
        return None
    dt = (t[-1] - t[0]) / (t.size - 1)
    return 1.0 / dt if dt > 0 else None


def load_signal(path: Path) -> tuple[np.ndarray, float | None]:
    """Возвращает (сигнал, частота дискретизации или None, если неизвестна)."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path).ravel(), None
    if suffix == ".wav":
        fs, data = wavfile.read(path)
        data = data.astype(np.float64)
        data = data[:, 0] if data.ndim > 1 else data
        return data / np.max(np.abs(data)), float(fs)   # wav хранит целые числа
    delimiter = "," if suffix == ".csv" else None
    skip = _data_start(path, delimiter)
    data = np.loadtxt(path, delimiter=delimiter, skiprows=skip)
    if data.ndim == 1:
        return data, None                          # один столбец отсчётов
    return data[:, 1], _fs_from_time(data[:, 0])   # (время, сигнал)


def estimate_carrier(xa: np.ndarray, fs: float) -> float:
    """Частота максимума спектра с уточнением по трём точкам (парабола)."""
    n = xa.size
    spec = np.abs(np.fft.fft(xa, 4 * n))
    k = int(np.argmax(spec))
    a, b, c = spec[max(k - 1, 0)], spec[k], spec[min(k + 1, spec.size - 1)]
    denom = a - 2 * b + c
    offset = 0.5 * (a - c) / denom if denom else 0.0
    freq = (k + offset) * fs / (4 * n)
    return freq if freq < fs / 2 else freq - fs


def decimate_staged(y: np.ndarray, fs: float, target_fs: float):
    """Понижение частоты в несколько приёмов: длинный антиалиасинг-фильтр
    одним шагом был бы огромным."""
    while fs > 1.05 * target_fs:
        factor = min(32, int(fs // target_fs))   # целое снизу: не проскочить цель
        if factor < 2:
            break
        y = resample_poly(y, 1, factor)
        fs /= factor
    return y, fs


def main():
    p = ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--fs", type=float, default=None,
                   help="частота дискретизации, Гц (по умолчанию — из файла)")
    p.add_argument("--fc", type=float, default=None, help="несущая, Гц")
    p.add_argument("--band", type=float, default=10_000, help="полоса модуляции, Гц")
    p.add_argument("--outdir", type=Path, default=None)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")   # консоль cp1251 не падает на «→»

    x, fs_file = load_signal(a.path)
    fs = a.fs if a.fs is not None else fs_file
    if fs is None:
        p.error("частота дискретизации не определена из файла — укажите --fs")
    xa = x if np.iscomplexobj(x) else hilbert(x)
    f0 = a.fc if a.fc is not None else estimate_carrier(xa, fs)
    print(f"Файл: {a.path.name}   отсчётов: {x.size}   длина: {x.size / fs * 1e3:.3f} мс")
    print(f"Частота дискретизации: {fs / 1e6:.6f} МГц"
          f"{' (из файла)' if a.fs is None else ' (--fs)'}")
    print(f"Пик спектра: {f0 / 1e6:.6f} МГц")

    # Перенос в 0: минус частота максимума, остаток уход в наклон фазы.
    z = xa * np.exp(-2j * np.pi * f0 * np.arange(x.size) / fs)

    # После переноса спектр односторонний и узкий, можно сильно проредить.
    target = max(4 * a.band, 200.0)
    z, fs2 = decimate_staged(z, fs, target)
    print(f"После децимации: {fs2 / 1e3:.3f} кГц, {z.size} отсчётов")

    phi = np.unwrap(np.angle(z))
    t = np.arange(z.size) / fs2
    slope, intercept = np.polyfit(t, phi, 1)
    fc = f0 + slope / (2 * np.pi)
    phi = phi - slope * t                          # снимаем уход частоты
    phi -= np.median(phi)                          # начало координат фазы
    print(f"Наклон фазы: {slope / (2 * np.pi):+.3f} Гц   →   несущая {fc / 1e6:.6f} МГц")

    print(f"СКО амплитуды огибающей: {np.std(np.abs(z)) / np.mean(np.abs(z)):.3%}")
    print(f"СКО фазы (без фильтрации): {np.std(phi):.4g} рад")

    low = max(0.5, a.band / 1000)
    sos = butter(4, [low, 0.9 * a.band], btype="band", fs=fs2, output="sos")
    if z.size > 100:
        phi_f = sosfiltfilt(sos, phi)
    else:
        print("Запись слишком короткая для фильтрации — вывожу нефильтрованную фазу")
        phi_f = phi
    print(f"СКО фазы после полосовой {low:.2f}–{0.9 * a.band:.0f} Гц: "
          f"{np.std(phi_f):.4g} рад, размах {np.ptp(phi_f):.4g} рад")

    outdir = a.outdir or a.path.parent
    np.savez(outdir / f"{a.path.stem}.phase.npz",
             t=t, phase=phi_f, phase_raw=phi, fs=fs2, fc=fc, amp=np.abs(z))

    f, s = welch(phi_f, fs2, nperseg=min(1 << 13, z.size))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    ax1.plot(t * 1e3, phi_f, lw=0.8)
    ax1.set(title=f"Восстановленная фаза: {a.path.name}", xlabel="Время, мс", ylabel="Фаза, рад")
    ax1.grid(alpha=0.25)
    ax2.semilogy(f[1:], s[1:])
    ax2.set(title="Спектр фазы", xlabel="Частота, Гц", ylabel="рад²/Гц")
    ax2.grid(alpha=0.25, which="both")
    png = outdir / f"{a.path.stem}.phase.png"
    fig.savefig(png, dpi=180)
    print(f"Сохранено: {png.name} и {a.path.stem}.phase.npz")
    plt.show()


if __name__ == "__main__":
    main()
