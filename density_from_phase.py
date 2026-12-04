"""Концентрация электронов из фазы двухцветного интерферометра (C1 + C3).

Два цвета зондируют одну и ту же плазму:
    C1 — 532,00 нм (несущая ~100 МГц),
    C3 — 1550,12 нм (несущая ~40 МГц).
Формула двухцветной интерферометрии разделяет вклады плазмы (N_e) и
изменения длины пути dL (вибрации, дрейф опоры), поэтому общий для обоих
лучей дрейф сокращается сам.

Вход  — файлы *.phase.npz от demod_phase_real.py (ключи t, phase).
Выход — <имя>.npz (t, dphi1, dphi2, Ne, dL), .csv и .png рядом с C1.

Запуск:
    python density_from_phase.py
    python density_from_phase.py --c1 Data/C1_....phase.npz --c3 Data/C3_....phase.npz
    python density_from_phase.py --ref 0 0.0002          # обнулить фазы по окну без плазмы
    python density_from_phase.py --lambda1 532 --lambda2 1550.12

Знак N_e следует из соглашения φ = −r_e·λ·N_e + 2π·dL/λ: плазма (n < 1)
уменьшает фазу, поэтому при её появлении N_e > 0. Если в вашей схеме знак
фазы перевёрнут (перепутаны I/Q), N_e поменяет знак — тогда умножьте фазу
на −1 перед расчётом.
"""

from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import physical_constants, pi

R_E = physical_constants["classical electron radius"][0]  # м

LAMBDA1 = 532.00e-9     # м, канал C1
LAMBDA2 = 1550.12e-9    # м, канал C3


def two_color_interferometry(dphi1, dphi2, lambda1, lambda2):
    """Возвращает (N_e, dL) в м⁻² и м.

    dphi1, dphi2 — развёрнутые изменения фазы в радианах
    относительно состояния без плазмы (числа или массивы).
    lambda1, lambda2 — вакуумные длины волн в метрах.
    """
    if lambda1 <= 0 or lambda2 <= 0 or lambda1 == lambda2:
        raise ValueError("Длины волн должны быть положительными и различными.")

    p1 = lambda1 * np.asarray(dphi1, dtype=float)
    p2 = lambda2 * np.asarray(dphi2, dtype=float)
    denom = (lambda2 - lambda1) * (lambda2 + lambda1)

    N_e = (p1 - p2) / (R_E * denom)
    dL = (lambda2**2 * p1 - lambda1**2 * p2) / (2 * pi * denom)
    return N_e, dL


def load_phase(path: Path) -> tuple[np.ndarray, np.ndarray, float | None]:
    """(t, phase, fs) из *.phase.npz."""
    if not path.exists():
        raise FileNotFoundError(f"нет файла {path}")
    d = np.load(path)
    if "t" not in d or "phase" not in d:
        raise KeyError(f"{path.name}: ожидались ключи t и phase, есть {d.files}")
    fs = float(d["fs"]) if "fs" in d.files else None
    return d["t"].astype(float), d["phase"].astype(float), fs


def align(t1, p1, t2, p2):
    """Приводит вторую фазу к сетке первой (если сетки различаются)."""
    if t1.shape == t2.shape and np.allclose(t1, t2):
        return p1, p2
    return p1, np.interp(t1, t2, p2)


def main():
    if hasattr(sys.stdout, "reconfigure"):      # до --help: в шапке есть «φ»
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    p = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    p.add_argument("--c1", type=Path, default=Path("Data/C1_3_12_sborka_1_00000.phase.npz"),
                   help="фаза канала C1 (532 нм)")
    p.add_argument("--c3", type=Path, default=Path("Data/C3_3_12_sborka_1_00000.phase.npz"),
                   help="фаза канала C3 (1550,12 нм)")
    p.add_argument("--lambda1", type=float, default=LAMBDA1 * 1e9, help="длина волны C1, нм")
    p.add_argument("--lambda2", type=float, default=LAMBDA2 * 1e9, help="длина волны C3, нм")
    p.add_argument("--ref", type=float, nargs=2, default=None,
                   metavar=("T0", "T1"),
                   help="окно [с], по которому фазы обнуляются (состояние без плазмы). "
                        "По умолчанию — как в npz (медиана записи)")
    p.add_argument("--outdir", type=Path, default=None, help="куда писать результаты")
    a = p.parse_args()

    lambda1 = a.lambda1 * 1e-9
    lambda2 = a.lambda2 * 1e-9

    t1, p1, fs1 = load_phase(a.c1)
    t3, p3, fs3 = load_phase(a.c3)
    if fs1 and fs3 and not np.isclose(fs1, fs3, rtol=1e-6):
        raise ValueError(f"разные частоты дискретизации: {fs1:.6g} и {fs3:.6g} Гц")
    p1, p3 = align(t1, p1, t3, p3)
    fs = fs1 or fs3

    if a.ref is not None:
        selection = (t1 >= a.ref[0]) & (t1 <= a.ref[1])
        if not selection.any():
            p.error("в окне --ref нет отсчётов")
        p1 = p1 - p1[selection].mean()
        p3 = p3 - p3[selection].mean()
        ref_note = f"фазы обнулены по окну {a.ref[0]:+.6g}…{a.ref[1]:+.6g} с"
    else:
        ref_note = "нуль фаз — опора из npz (медиана записи)"

    N_e, dL = two_color_interferometry(p1, p3, lambda1, lambda2)

    print(f"Каналы: {a.c1.name} (λ={a.lambda1:.2f} нм) + {a.c3.name} (λ={a.lambda2:.2f} нм)")
    print(f"Отсчётов: {t1.size}, fs = {fs / 1e3:.3f} кГц, "
          f"окно {t1[0] * 1e3:.3f}…{t1[-1] * 1e3:.3f} мс")
    print(ref_note)
    print(f"dphi1: СКО {np.std(p1):.4g} рад, размах {np.ptp(p1):.4g} рад")
    print(f"dphi3: СКО {np.std(p3):.4g} рад, размах {np.ptp(p3):.4g} рад")
    print(f"N_e : среднее {N_e.mean():+.3e} м⁻², СКО {N_e.std():.3e} м⁻², "
          f"размах {np.ptp(N_e):.3e} м⁻²")
    print(f"      мин {N_e.min():+.3e} при t={t1[np.argmin(N_e)] * 1e3:+.3f} мс, "
          f"макс {N_e.max():+.3e} при t={t1[np.argmax(N_e)] * 1e3:+.3f} мс")
    print(f"dL  : СКО {dL.std():.3e} м ({dL.std() * 1e9:.3f} нм), "
          f"размах {np.ptp(dL) * 1e9:.3f} нм")

    step = max(1, t1.size // 12)
    print("\n  t, мс    N_e, 10¹⁷ м⁻²    dL, нм")
    for i in range(0, t1.size, step):
        print(f"{t1[i] * 1e3:8.3f} {N_e[i] * 1e-17:16.3f} {dL[i] * 1e9:11.3f}")

    outdir = a.outdir or a.c1.parent
    outdir.mkdir(parents=True, exist_ok=True)
    shot = re.sub(r"^C\d+_*", "", a.c1.stem.split(".")[0])   # C1_3_12_... -> 3_12_...
    stem = f"C1_C3_{shot}_density"
    np.savez(outdir / f"{stem}.npz", t=t1, dphi1=p1, dphi2=p3, Ne=N_e, dL=dL,
             lambda1=lambda1, lambda2=lambda2, fs=fs)
    np.savetxt(outdir / f"{stem}.csv", np.column_stack([t1 * 1e3, N_e, dL * 1e9]),
               delimiter=",", fmt="%.6g", header="t_ms,Ne_m-2,dL_m", comments="")

    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    ax[0].plot(t1 * 1e3, N_e * 1e-17, "crimson", lw=0.9)
    ax[0].set(ylabel="N$_e$, 10$^{17}$ м$^{-2}$",
              title=f"Плотность электронов: C1 {a.lambda1:.0f} нм + C3 {a.lambda2:.2f} нм")
    ax[0].axhline(0, color="k", lw=0.6, alpha=0.4)
    ax[1].plot(t1 * 1e3, dL * 1e9, "steelblue", lw=0.9)
    ax[1].set(xlabel="Время, мс", ylabel="dL, нм",
              title="Изменение длины пути (общий дрейф)")
    for a_ in ax:
        a_.grid(alpha=0.25)
    png = outdir / f"{stem}.png"
    fig.savefig(png, dpi=180)
    print(f"\nСохранено: {png.name}, {stem}.npz, {stem}.csv")
    if sys.stdout.isatty():          # из консоли показываем, из скрипта — нет
        plt.show()


if __name__ == "__main__":
    main()
