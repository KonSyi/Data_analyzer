"""Пакетные расчёты без графического интерфейса.

Примеры:
    python run_pipeline.py prepare
    python run_pipeline.py prepare --jobs 8      # 8 процессов
    python run_pipeline.py demod                 # все записи, 10 кГц
    python run_pipeline.py demod --only-new      # только ещё не посчитанные
    python run_pipeline.py demod --band 5 --low 5
    python run_pipeline.py density --channels C1 C3
    python run_pipeline.py density --a 20261204_134702_C1 --b 20261204_133147_C3
    python run_pipeline.py list
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pmview import batch, config, rawdata, store, tasks


def _utf8_console() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _progress(prefix: str = ""):
    last = [-100]

    def callback(frac: float, message: str) -> None:
        pct = int(max(0.0, min(1.0, frac)) * 100)
        if pct == 100 or pct // 10 != last[0] // 10:
            print(f"{prefix}{pct:3d}% {message}", flush=True)
            last[0] = pct

    return callback


def _paths(args) -> tuple[Path, Path, Path]:
    return Path(args.data_dir), Path(args.cache_dir), Path(args.results_dir)


def _requested_workers(args) -> int:
    return int(args.jobs) if getattr(args, "jobs", 0) else batch.auto_workers()


def _report_workers(records, args) -> int:
    workers = tasks.plan_workers(records, _requested_workers(args))
    print(f"  записей: {len(records)}, процессов: {workers}")
    return workers


def cmd_prepare(args) -> int:
    data_dir, cache_dir, _ = _paths(args)
    records = [r for r in rawdata.scan_folder(data_dir, cache_dir) if not r.error]
    if not records:
        print(f"В {data_dir} нет записей")
        return 1
    workers = _report_workers(records, args)
    result = tasks.prepare_all(records, cache_dir, None,
                               progress=_progress("prepare: "), workers=workers)
    print(f"Готово: {len(result['records'])}; ошибок: {len(result['errors'])}")
    for path, error in result["errors"]:
        print(f"  {path}: {error}")
    return 0 if not result["errors"] else 1


def _demod_params(args) -> config.DemodParams:
    crop = None
    if args.crop is not None:
        crop = (args.crop[0] * 1e-3, args.crop[1] * 1e-3)
    params = config.DemodParams(
        band=float(args.band) * 1e3,
        low=float(args.low),
        order=int(args.order),
        oversample=float(args.oversample),
        fc_mode="manual" if args.fc is not None else "auto",
        fc=float(args.fc) * 1e6 if args.fc is not None else None,
        fs=float(args.fs) * 1e9 if args.fs is not None else None,
        crop_start=crop[0] if crop else None,
        crop_end=crop[1] if crop else None,
        sign=-1.0 if args.invert else 1.0,
        detrend=not args.no_detrend,
    )
    params.validate()
    return params


def cmd_demod(args) -> int:
    data_dir, cache_dir, results_dir = _paths(args)
    st = store.ResultsStore(results_dir)
    records = [r for r in rawdata.scan_folder(data_dir, cache_dir) if not r.error]
    if args.files:
        wanted = {Path(p).stem for p in args.files}
        records = [r for r in records if r.stem in wanted]
    if args.only_new:
        records = tasks.select_new_records(records, st)
        if not records:
            print("Новых записей нет — для всех уже есть сохранённый расчёт фазы")
            return 0
    if not records:
        print("Нет записей для расчёта")
        return 1
    params = _demod_params(args)
    workers = _report_workers(records, args)
    print(f"Демодуляция {len(records)} записей: полоса {params.band / 1e3:g} кГц, "
          f"низ {params.low:g} Гц, f0 "
          f"{'авто' if params.fc_mode == 'auto' else f'{params.fc / 1e6:.6f} МГц'}")
    result = tasks.demod_many(records, params, cache_dir, st,
                              progress=_progress("demod: "), workers=workers)
    for outcome in result["outcomes"]:
        entry = outcome["entry"]
        summary = entry.get("summary") or {}
        resolved = entry.get("resolved") or {}
        print(f"  {entry['id']}: f0={float(resolved.get('fc', 0)) / 1e6:.6f} МГц, "
              f"{int(resolved.get('n', 0))} отсч., СКО "
              f"{float(summary.get('phase_std', 0)):.4g} рад")
    for path, error in result["errors"]:
        print(f"  ОШИБКА {Path(path).name}: {error}")
    return 0 if not result["errors"] else 1


def _pick_runs(args, st: store.ResultsStore) -> tuple[dict, dict]:
    runs = [r for r in st.load() if r.get("kind") == "demod"]
    if args.a and args.b:
        a = st.get(args.a)
        b = st.get(args.b)
        if a is None or b is None:
            raise SystemExit("Указанные id не найдены в индексе Results")
        return a, b
    channels = args.channels or ["C1", "C3"]
    if len(channels) != 2:
        raise SystemExit("--channels требует ровно два канала")
    if not runs:
        raise SystemExit("Нет сохранённых фазовых расчётов: сначала выполните demod")
    shot = args.shot or runs[0].get("shot")
    picked = []
    for channel in channels:
        candidates = [r for r in runs
                      if r.get("channel") == channel and r.get("shot") == shot]
        if not candidates:
            available = sorted({(r.get("shot"), r.get("channel")) for r in runs})
            raise SystemExit(f"Нет фазового расчёта для {channel} (shot={shot}). "
                             f"Есть: {available}")
        candidates.sort(key=lambda r: str(r.get("created", "")), reverse=True)
        picked.append(candidates[0])
    return picked[0], picked[1]


def cmd_density(args) -> int:
    _, _, results_dir = _paths(args)
    st = store.ResultsStore(results_dir)
    a, b = _pick_runs(args, st)
    channels = [a.get("channel") or "A", b.get("channel") or "B"]
    lambda1 = args.lambda1 or config.CHANNEL_WAVELENGTHS_NM.get(channels[0], 532.0)
    lambda2 = args.lambda2 or config.CHANNEL_WAVELENGTHS_NM.get(channels[1], 1550.12)
    ref_start = ref_end = None
    if args.ref is not None:
        ref_start, ref_end = args.ref[0] * 1e-3, args.ref[1] * 1e-3
    params = config.DensityParams(
        lambda1_nm=float(lambda1),
        lambda2_nm=float(lambda2),
        ref_mode=args.ref_mode,
        ref_start=ref_start,
        ref_end=ref_end,
        detrend=bool(args.detrend),
        smooth=int(args.smooth),
        sign1=-1.0 if args.invert1 else 1.0,
        sign2=-1.0 if args.invert2 else 1.0,
        gain1=float(args.gain1),
        gain2=float(args.gain2),
    )
    if ref_start is None and params.ref_mode == "window":
        d1 = st.load_phase(a)
        d2 = st.load_phase(b)
        start = max(float(d1["t"][0]), float(d2["t"][0]))
        end = min(float(d1["t"][-1]), float(d2["t"][-1]))
        if not end > start:
            raise SystemExit("У выбранных расчётов нет общего интервала времени")
        params.ref_mode = "window"
        params.ref_start = start + 0.05 * (end - start)
        params.ref_end = start + 0.18 * (end - start)
        print(f"Опорное окно по умолчанию: {params.ref_start * 1e3:+.3f}…"
              f"{params.ref_end * 1e3:+.3f} мс")
    params.validate()
    print(f"Плотность: {channels[0]} ({lambda1} нм) + {channels[1]} ({lambda2} нм)")
    result = tasks.density_from_entries(a, b, params, st,
                                        progress=_progress("density: "))
    entry = result["entry"]
    summary = result["result"].summary
    print(f"Сохранено: {entry['id']}")
    print(f"  Ne: среднее {summary['ne_mean']:.4g} м^-2, СКО {summary['ne_std']:.4g} м^-2")
    print(f"  dL: СКО {summary['dl_std'] * 1e9:.3f} нм, размах "
          f"{summary['dl_ptp'] * 1e9:.3f} нм")
    png = st.resolve_file(entry, "png")
    print(f"  {png}")
    return 0


def cmd_list(args) -> int:
    _, _, results_dir = _paths(args)
    st = store.ResultsStore(results_dir)
    runs = st.load()
    if not runs:
        print("Результатов нет")
        return 0
    for run in runs:
        summary = run.get("summary") or {}
        extra = ""
        if run.get("kind") == "density":
            extra = f" Ne СКО {float(summary.get('ne_std', 0)) * 1e-17:.3f}e17 м^-2"
        elif summary.get("phase_std") is not None:
            extra = f" СКО фазы {float(summary['phase_std']):.4g} рад"
        print(f"{run.get('id'):40s} {run.get('kind'):7s} {run.get('label', ''):8s} "
              f"{run.get('created', '')}{extra}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(config.DATA_DIR))
    p.add_argument("--cache-dir", default=str(config.CACHE_DIR))
    p.add_argument("--results-dir", default=str(config.RESULTS_DIR))
    p.add_argument("--jobs", type=int, default=0, metavar="N",
                   help="число процессов пакетного расчёта (0 — автоматически)")
    sub = p.add_subparsers(dest="command", required=True)
    # --jobs можно ставить и до, и после подкоманды
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--jobs", type=int, default=argparse.SUPPRESS, metavar="N",
                        help="число процессов пакетного расчёта (0 — автоматически)")

    sp = sub.add_parser("prepare", parents=[common],
                        help="прочитать все записи и создать кэш")
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("demod", parents=[common], help="демодуляция (фаза)")
    sp.add_argument("files", nargs="*", help="имена записей (по умолчанию все)")
    sp.add_argument("--band", type=float, default=10.0, help="полоса, кГц")
    sp.add_argument("--low", type=float, default=10.0, help="нижняя граница, Гц")
    sp.add_argument("--order", type=int, default=4)
    sp.add_argument("--oversample", type=float, default=8.0)
    sp.add_argument("--fc", type=float, default=None, help="несущая, МГц (вручную)")
    sp.add_argument("--fs", type=float, default=None,
                    help="частота дискретизации, ГГц (если в файле нет столбца времени)")
    sp.add_argument("--crop", type=float, nargs=2, default=None, metavar=("T0", "T1"),
                    help="окно анализа, мс")
    sp.add_argument("--invert", action="store_true", help="инвертировать фазу")
    sp.add_argument("--no-detrend", action="store_true", help="не убирать тренд")
    sp.add_argument("--only-new", action="store_true",
                    help="считать только записи без сохранённого расчёта фазы")
    sp.set_defaults(func=cmd_demod)

    sp = sub.add_parser("density", help="двухцветная плотность")
    sp.add_argument("--a", help="id расчёта канала A")
    sp.add_argument("--b", help="id расчёта канала B")
    sp.add_argument("--channels", nargs=2, help="каналы, например C1 C3")
    sp.add_argument("--shot", default=None, help="метка сборки (по умолчанию из первого)")
    sp.add_argument("--lambda1", type=float, default=None, help="λ A, нм")
    sp.add_argument("--lambda2", type=float, default=None, help="λ B, нм")
    sp.add_argument("--ref", type=float, nargs=2, default=None, metavar=("T0", "T1"),
                    help="опорное окно, мс")
    sp.add_argument("--ref-mode", choices=["window", "median", "none"],
                    default="window")
    sp.add_argument("--detrend", action="store_true",
                    help="снять линейный тренд по опорному окну")
    sp.add_argument("--smooth", type=int, default=0)
    sp.add_argument("--gain1", type=float, default=1.0)
    sp.add_argument("--gain2", type=float, default=1.0)
    sp.add_argument("--invert1", action="store_true")
    sp.add_argument("--invert2", action="store_true")
    sp.set_defaults(func=cmd_density)

    sp = sub.add_parser("list", help="показать сохранённые расчёты")
    sp.set_defaults(func=cmd_list)
    return p


def main() -> int:
    _utf8_console()
    args = build_parser().parse_args()
    try:
        return int(args.func(args))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
