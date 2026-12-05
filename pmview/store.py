"""Сохранённые результаты: папка на расчёт, индекс, загрузка, импорт старых npz.

Каждый расчёт живёт в Results/<id>/ и содержит npz, csv, png и миниатюру,
а краткая карточка — в Results/index.json. Открытие результата читает только
маленький npz, поэтому список и графики появляются мгновенно.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import config

INDEX_VERSION = 2

_KIND_NAMES = {"demod": "Фаза", "density": "Плотность"}


def _rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(config.ROOT_DIR.resolve()).as_posix()
    except ValueError:
        return str(path)


def _abs(path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else config.ROOT_DIR / p


def norm_source(value: str | Path) -> str:
    """Нормализованный путь источника для сравнения записей и результатов."""
    try:
        path = Path(str(value))
        if not path.is_absolute():
            path = config.ROOT_DIR / path
        return os.path.normcase(str(path.resolve()))
    except (OSError, ValueError):
        return os.path.normcase(str(value))


def _iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds") if ts else \
        datetime.now().astimezone().isoformat(timespec="seconds")


def _make_thumbnail(png: Path, thumb: Path, size: tuple[int, int] = (420, 280)) -> bool:
    try:
        from PIL import Image
    except ImportError:
        return False
    try:
        with Image.open(png) as im:
            im = im.convert("RGB")
            im.thumbnail(size, Image.LANCZOS)
            thumb.parent.mkdir(parents=True, exist_ok=True)
            im.save(thumb, quality=88)
        return True
    except (OSError, ValueError):
        return False


class RunWriter:
    """Пошаговое сохранение одного расчёта."""

    def __init__(self, store: "ResultsStore", run_id: str, run_dir: Path,
                 entry: dict[str, Any]):
        self.store = store
        self.run_id = run_id
        self.run_dir = run_dir
        self.entry = entry

    def _file_key(self, suffix: str) -> str:
        if suffix == ".npz":
            return "phase" if self.entry.get("kind") == "demod" else "density"
        if suffix == ".csv":
            return "csv"
        return "png"

    def save_arrays(self, filename: str, **arrays) -> Path:
        path = self.run_dir / filename
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
        self.entry["files"][self._file_key(path.suffix)] = path.name
        return path

    def save_csv(self, filename: str, header: str, columns: list[np.ndarray]) -> Path:
        path = self.run_dir / filename
        data = np.column_stack(columns)
        np.savetxt(path, data, delimiter=",", fmt="%.7g", header=header, comments="")
        self.entry["files"][self._file_key(path.suffix)] = path.name
        return path

    def save_figure(self, fig, filename: str) -> Path:
        path = self.run_dir / filename
        try:
            fig.savefig(path, dpi=170, facecolor="white")
        finally:
            # явно освобождаем память: в пакете фигур может быть много
            fig.clear()
        self.entry["files"][self._file_key(path.suffix)] = path.name
        thumb = self.run_dir / "thumb.png"
        if _make_thumbnail(path, thumb):
            self.entry["files"]["thumb"] = thumb.name
        return path

    def finish(self, summary: dict[str, Any], resolved: dict[str, Any]) -> dict[str, Any]:
        self.entry["summary"] = summary
        self.entry["resolved"] = resolved
        path = self.run_dir / "run.json"
        text = json.dumps(self.entry, ensure_ascii=False, indent=1)
        path.write_text(text, encoding="utf-8")
        return self.entry

    def abort(self) -> None:
        shutil.rmtree(self.run_dir, ignore_errors=True)


class ResultsStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.index_path = self.root / "index.json"
        self._runs: list[dict[str, Any]] | None = None
        self._lock = threading.RLock()

    # ---------- индекс ----------
    def load(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._runs is None:
                self._runs = self._read_index()
            return list(self._runs)

    def _read_index(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            runs = data.get("runs", [])
            if isinstance(runs, list):
                return [r for r in runs if isinstance(r, dict)]
        except (OSError, ValueError):
            pass
        return []

    def _write_index(self, runs: list[dict[str, Any]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {"version": INDEX_VERSION, "updated": _iso(), "runs": runs}
        tmp = self.index_path.with_name(f"{self.index_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.index_path)

    def add(self, entry: dict[str, Any]) -> None:
        with self._lock:
            runs = self._read_index()
            runs = [r for r in runs if r.get("id") != entry.get("id")]
            runs.append(entry)
            runs.sort(key=lambda r: str(r.get("created", "")), reverse=True)
            self._write_index(runs)
            self._runs = runs

    def remove(self, run_id: str, delete_files: bool = True) -> None:
        with self._lock:
            runs = self._read_index()
            keep = []
            for r in runs:
                if r.get("id") != run_id:
                    keep.append(r)
                    continue
                if delete_files and not r.get("readonly") and r.get("dir"):
                    shutil.rmtree(self.root / r["dir"], ignore_errors=True)
            self._write_index(keep)
            self._runs = keep

    def rebuild(self) -> list[dict[str, Any]]:
        """Пересобрать индекс по папкам Results/*/run.json (старые импорты сохраняются)."""
        with self._lock:
            old = self._read_index()
            legacy = [r for r in old if r.get("legacy")]
            runs: list[dict[str, Any]] = []
            if self.root.exists():
                for run_json in sorted(self.root.glob("*/run.json"), reverse=True):
                    try:
                        entry = json.loads(run_json.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    entry["dir"] = run_json.parent.name
                    entry["files_base"] = "run"
                    runs.append(entry)
            ids = {r.get("id") for r in runs}
            runs.extend(r for r in legacy if r.get("id") not in ids)
            runs.sort(key=lambda r: str(r.get("created", "")), reverse=True)
            self._write_index(runs)
            self._runs = runs
            return runs

    def get(self, run_id: str) -> dict[str, Any] | None:
        for run in self.load():
            if run.get("id") == run_id:
                return run
        return None

    def processed_sources(self, kind: str | None = "demod") -> set[str]:
        """Источники, для которых уже есть сохранённый расчёт (норм. пути).

        Используется кнопкой «Только новые», чтобы не считать заново записи,
        которые уже обработаны.
        """
        sources: set[str] = set()
        for run in self.load():
            if kind is not None and run.get("kind") != kind:
                continue
            source = run.get("source")
            if source:
                sources.add(norm_source(str(source)))
        return sources

    # ---------- новый расчёт ----------
    def begin_run(self, kind: str, label: str, params: dict[str, Any],
                  source: str, channels: list[str], shot: str,
                  channel: str | None = None) -> RunWriter:
        if kind not in _KIND_NAMES:
            raise ValueError(f"неизвестный тип расчёта: {kind}")
        self.root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = re.sub(r"[^\w.-]+", "_", label, flags=re.UNICODE).strip("._") or kind
        run_id = f"{stamp}_{safe}"
        # В параллельном пакете несколько процессов могут начать расчёт с
        # одинаковой меткой в одну секунду. Каталог создаётся атомарно, поэтому
        # занятое имя надёжно определяется через FileExistsError, а не через
        # проверку «существует ли» (между проверкой и mkdir — гонка).
        candidate = run_id
        n = 2
        while True:
            try:
                run_dir = self.root / candidate
                run_dir.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                candidate = f"{run_id}_{n}"
                n += 1
        run_id = candidate
        entry: dict[str, Any] = {
            "version": 1,
            "id": run_id,
            "dir": run_id,
            "files_base": "run",
            "kind": kind,
            "created": _iso(),
            "label": label,
            "channel": channel,
            "channels": channels,
            "shot": shot,
            "source": source,
            "params": params,
            "resolved": {},
            "summary": {},
            "files": {},
            "readonly": False,
            "legacy": False,
            "time_shift": 0.0,
        }
        return RunWriter(self, run_id, run_dir, entry)

    # ---------- файлы результата ----------
    def resolve_file(self, entry: dict[str, Any], key: str) -> Path | None:
        rel = (entry.get("files") or {}).get(key)
        if not rel:
            return None
        if entry.get("files_base") == "run":
            return self.root / entry.get("dir", entry.get("id", "")) / rel
        return _abs(rel)

    def load_phase(self, entry: dict[str, Any]) -> dict[str, Any]:
        path = self.resolve_file(entry, "phase")
        if path is None or not path.exists():
            raise FileNotFoundError(f"нет файла фазы для {entry.get('id')}")
        with np.load(path, allow_pickle=False) as d:
            keys = set(d.files)
            out = {k: d[k].copy() for k in keys if k not in ("meta", "kind")}
            meta = None
            if "meta" in keys:
                try:
                    meta = json.loads(str(d["meta"]))
                except ValueError:
                    meta = None
        if "phase" not in out:
            raise KeyError(f"{path.name}: нет массива phase")
        t = np.asarray(out.get("t", np.array([])), dtype=float)
        if t.size != out["phase"].size:
            fs0 = float(out.get("fs", 0.0) or 0.0)
            if fs0 <= 0:
                raise KeyError(f"{path.name}: нет ни t, ни fs")
            t = np.arange(out["phase"].size) / fs0
        shift = float(entry.get("time_shift") or 0.0)
        out["t"] = t + shift
        out["phase"] = np.asarray(out["phase"], dtype=float)
        if "phase_raw" in out:
            out["phase_raw"] = np.asarray(out["phase_raw"], dtype=float)
        if "amp" in out:
            out["amp"] = np.asarray(out["amp"], dtype=float)
        out["fs"] = float(out.get("fs", (entry.get("resolved") or {}).get("fs", 0.0)) or 0.0)
        out["meta"] = meta or {}
        out["entry"] = entry
        out["channel"] = entry.get("channel")
        resolved = entry.get("resolved") or {}
        params = entry.get("params") or {}
        # Несущая результата: в ручном режиме — заданное значение, в авто —
        # уточнённая по наклону фазы оценка. Старые карточки ручного режима
        # хранили в resolved.fc уточнённую оценку, поэтому заданную несущую
        # берём из params.fc.
        estimate_value = resolved.get("fc_fine")
        if estimate_value is None:
            estimate_value = resolved.get("fc")
        if estimate_value is None:
            estimate_value = out.get("fc_fine", out.get("fc", 0.0))
        estimate = float(np.asarray(estimate_value).item())
        fc_value = estimate
        if params.get("fc_mode") == "manual" and params.get("fc"):
            fc_value = float(np.asarray(params["fc"]).item())
        out["fc"] = fc_value
        out["fc_estimate"] = estimate
        return out

    def load_density(self, entry: dict[str, Any]) -> dict[str, Any]:
        path = self.resolve_file(entry, "density")
        if path is None or not path.exists():
            raise FileNotFoundError(f"нет файла плотности для {entry.get('id')}")
        with np.load(path, allow_pickle=False) as d:
            keys = set(d.files)
            out = {k: d[k].copy() for k in keys if k not in ("meta", "kind")}
            meta = None
            if "meta" in keys:
                try:
                    meta = json.loads(str(d["meta"]))
                except ValueError:
                    meta = None
        shift = float(entry.get("time_shift") or 0.0)
        out["t"] = np.asarray(out["t"], dtype=float) + shift
        out["meta"] = meta or {}
        out["entry"] = entry
        return out

    # ---------- импорт старых результатов ----------
    def import_legacy(self, data_dir: Path) -> int:
        data_dir = Path(data_dir)
        if not data_dir.exists():
            return 0
        with self._lock:
            runs = self._read_index()
            known = {r.get("legacy_path") for r in runs if r.get("legacy")}
            added = 0
            thumb_dir = self.root / "_thumbs"
            for npz in sorted(data_dir.rglob("*.npz")):
                name = npz.name.lower()
                if "phase" not in name and "density" not in name:
                    continue
                rel = _rel(npz)
                if rel in known:
                    continue
                entry = self._legacy_entry(npz, data_dir, thumb_dir)
                if entry is None:
                    continue
                entry["legacy_path"] = rel
                runs.append(entry)
                known.add(rel)
                added += 1
            if added:
                runs.sort(key=lambda r: str(r.get("created", "")), reverse=True)
                self._write_index(runs)
                self._runs = runs
            return added

    def _legacy_entry(self, npz: Path, data_dir: Path,
                      thumb_dir: Path) -> dict[str, Any] | None:
        try:
            with np.load(npz, allow_pickle=False) as d:
                keys = set(d.files)
                if "phase" in keys:
                    kind = "demod"
                    phase = np.asarray(d["phase"], dtype=float)
                    summary = {
                        "phase_std": float(np.std(phase)),
                        "phase_ptp": float(np.ptp(phase)),
                        "n": int(phase.size),
                        "fs": float(d["fs"]) if "fs" in keys else None,
                    }
                    fs = float(d["fs"]) if "fs" in keys else None
                    fc = float(d["fc"]) if "fc" in keys else None
                elif "Ne" in keys:
                    kind = "density"
                    ne = np.asarray(d["Ne"], dtype=float)
                    summary = {
                        "ne_mean": float(np.mean(ne)),
                        "ne_std": float(np.std(ne)),
                        "ne_min": float(np.min(ne)),
                        "ne_max": float(np.max(ne)),
                        "n": int(ne.size),
                    }
                    fs = float(d["fs"]) if "fs" in keys else None
                    fc = None
                else:
                    return None
        except (OSError, ValueError, KeyError):
            return None
        stem = npz.stem
        base_stem = re.sub(r"(\.phase|_density)$", "", stem)
        channel = None
        channels: list[str] = []
        m = re.match(r"^C(\d+)[_]", base_stem)
        if m:
            channel = f"C{m.group(1)}"
            channels = [channel]
        if kind == "density":
            chans = re.findall(r"C(\d+)", base_stem)
            channels = [f"C{c}" for c in chans[:2]]
            channel = None
        shot = re.sub(r"^(?:C\d+_)+", "", base_stem).strip() or base_stem
        source_png = None
        for cand in (npz.with_suffix(".png"), npz.with_name(stem + ".png")):
            if cand.exists():
                source_png = cand
                break
        # Сдвиг времени: старые npz писали t от начала записи, а не от триггера.
        shift = 0.0
        csv_path = npz.with_name(base_stem + ".csv")
        if not csv_path.exists():
            chans = re.findall(r"C(\d+)", base_stem)
            shot_part = re.sub(r"^(?:C\d+_)+", "", base_stem)
            for ch in chans:
                candidate = npz.with_name(f"C{ch}_{shot_part}.csv")
                if candidate.exists():
                    csv_path = candidate
                    break
        trigger = None
        if csv_path.exists():
            try:
                from . import rawdata
                hdr = rawdata.scan_header(csv_path)
                trigger = hdr.get("trigger")
                # t0 из первой строки данных
                with csv_path.open("r", encoding="utf-8", errors="replace") as fh:
                    for i, line in enumerate(fh):
                        if i < int(hdr.get("data_start", 0)):
                            continue
                        parts = re.split(r"[,\s;]+", line.strip())
                        if len(parts) >= 2:
                            shift = float(parts[0])
                        break
            except (OSError, ValueError):
                shift = 0.0
        files: dict[str, str] = {"phase" if kind == "demod" else "density": _rel(npz)}
        if source_png is not None:
            files["png"] = _rel(source_png)
        thumb = thumb_dir / f"{npz.stem}.png"
        if source_png is not None and not thumb.exists():
            _make_thumbnail(source_png, thumb)
        if thumb.exists():
            files["thumb"] = _rel(thumb)
        created = _iso(npz.stat().st_mtime)
        channel_label = channel or ("+".join(channels) if channels else stem)
        return {
            "version": 1,
            "id": f"legacy_{npz.stem}",
            "dir": "",
            "files_base": "root",
            "kind": kind,
            "created": created,
            "label": channel_label,
            "channel": channel,
            "channels": channels,
            "shot": shot,
            "source": _rel(csv_path) if csv_path.exists() else "",
            "params": {"legacy": True},
            "resolved": {"fc": fc, "fs": fs},
            "summary": summary,
            "files": files,
            "readonly": True,
            "legacy": True,
            "time_shift": shift,
            "trigger": trigger,
        }


def kind_title(kind: str) -> str:
    return _KIND_NAMES.get(kind, kind)
