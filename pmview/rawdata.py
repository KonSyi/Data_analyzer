"""Чтение реальных записей, кэш сигнала и быстрые превью.

Тяжёлая часть работы — разобрать текстовый экспорт осциллографа. Результат
один раз сохраняется в cache/raw/*.npy и дальше открывается как memmap
мгновенно. Рядом лежит JSON с частотой дискретизации, t0 и параметрами
заголовка. Обзорный спектр и огибающая кэшируются отдельно в cache/spec/*.npz.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import config, spectra
from .errors import check_stop

CACHE_VERSION = 3
PREVIEW_VERSION = 2
TEXT_SUFFIXES = {".csv", ".txt", ".dat", ".tsv"}
#: столько секунд пустой файл считается «ещё создаётся», позже — битым
EMPTY_FILE_GRACE_S = 30.0

Progress = Callable[[float, str], None] | None
Stop = Callable[[], bool] | None


@dataclass
class RecordInfo:
    path: str
    stem: str
    channel: str | None
    shot: str
    suffix: str
    fs: float | None = None
    t0: float = 0.0
    n: int = 0
    trigger: str | None = None
    complex: bool = False
    fc: float | None = None
    cached: bool = False
    cache_npy: str | None = None
    cache_json: str | None = None
    cache_mtime: float = 0.0
    source_size: int = 0
    source_mtime: float = 0.0
    header: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    #: файл обнаружен в момент записи (размер менялся во время опроса) —
    #: пакетные расчёты такие записи пропускают до следующего обновления
    writing: bool = False

    @property
    def file(self) -> Path:
        return Path(self.path)

    @property
    def duration(self) -> float | None:
        if self.fs and self.n:
            return self.n / self.fs
        return None

    @property
    def title(self) -> str:
        return self.channel or self.stem

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecordInfo":
        allowed = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        clean = {k: v for k, v in data.items() if k in allowed}
        return cls(**clean)


def channel_from_name(stem: str) -> str | None:
    m = re.match(r"^\s*C(\d+)(?:[_\-\s.]|$)", stem, re.IGNORECASE)
    return f"C{m.group(1)}" if m else None


def shot_from_name(stem: str) -> str:
    return re.sub(r"^\s*C\d+[_\-.\s]+", "", stem, flags=re.IGNORECASE).strip() or stem


def _cache_base(path: Path, cache_dir: Path) -> Path:
    key = hashlib.sha1(str(path.resolve()).lower().encode("utf-8")).hexdigest()[:8]
    safe = re.sub(r"[^\w.-]+", "_", path.stem, flags=re.UNICODE)[:90].strip("._")
    return Path(cache_dir) / "raw" / f"{safe or 'record'}__{key}"


def cache_paths(path: Path, cache_dir: Path) -> tuple[Path, Path]:
    base = _cache_base(path, cache_dir)
    return base.with_suffix(".npy"), base.with_suffix(".json")


def preview_path(path: Path, cache_dir: Path) -> Path:
    base = _cache_base(path, cache_dir)
    return Path(cache_dir) / "spec" / f"{base.stem}__spec.npz"


def _file_stat(path: Path) -> tuple[int, float]:
    st = path.stat()
    return int(st.st_size), float(st.st_mtime)


def scan_header(path: Path) -> dict[str, Any]:
    """Первые строки файла: начало данных, разделитель, триггер, прибор."""
    info: dict[str, Any] = {
        "data_start": 0,
        "delimiter": None,
        "ncols": 1,
        "trigger": None,
        "instrument": None,
        "segments": None,
        "header_lines": 0,
    }
    lines: list[str] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i >= 160:
                    break
                lines.append(line.rstrip("\r\n"))
    except OSError as exc:
        info["error"] = str(exc)
        return info
    info["header_lines"] = len(lines)
    start = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        token = re.split(r"[,\s;]+", stripped, maxsplit=1)[0]
        try:
            float(token)
        except ValueError:
            if stripped.startswith("#") and info["trigger"] is None:
                parts = [p.strip() for p in stripped.split(",")]
                if len(parts) >= 2:
                    info["trigger"] = parts[1]
            elif stripped.startswith("Segments"):
                parts = [p.strip() for p in stripped.split(",")]
                if len(parts) >= 2:
                    try:
                        info["segments"] = int(float(parts[1]))
                    except ValueError:
                        pass
            if info["instrument"] is None and i == 0:
                info["instrument"] = stripped.split(",")[0].strip() or None
            continue
        start = i
        if "," in stripped:
            info["delimiter"] = ","
        elif "\t" in stripped:
            info["delimiter"] = "\t"
        elif ";" in stripped:
            info["delimiter"] = ";"
        else:
            info["delimiter"] = None
        info["ncols"] = max(1, len(re.split(r"[,\t;]+", stripped)) if info["delimiter"] else len(stripped.split()))
        break
    info["data_start"] = 0 if start is None else start
    return info


def probe(path: Path, cache_dir: Path) -> RecordInfo:
    """Карточка записи без чтения данных (заголовок + существующий кэш)."""
    path = Path(path)
    stem = path.stem
    channel = channel_from_name(stem)
    shot = shot_from_name(stem)
    suffix = path.suffix.lower()
    try:
        size, mtime = _file_stat(path)
    except OSError as exc:
        return RecordInfo(path=str(path), stem=stem, channel=channel, shot=shot,
                          suffix=suffix, error=f"нет доступа: {exc}")
    header = scan_header(path) if suffix in TEXT_SUFFIXES else {"data_start": 0}
    # Файл, который ещё пишется, нельзя ни кэшировать, ни считать: его
    # заголовок может оказаться без данных, а хвост — обрезанным.
    empty = size == 0
    writing = empty
    try:
        size_after, mtime_after = _file_stat(path)
    except OSError:
        size_after, mtime_after = size, mtime
    if (size_after, mtime_after) != (size, mtime):
        writing = True
        size, mtime = size_after, mtime_after
    npy, js = cache_paths(path, cache_dir)
    info = RecordInfo(path=str(path), stem=stem, channel=channel, shot=shot,
                      suffix=suffix, source_size=size, source_mtime=mtime,
                      trigger=header.get("trigger"),
                      writing=writing,
                      header={k: v for k, v in header.items() if k in
                              ("instrument", "segments", "delimiter", "ncols", "data_start")},
                      cache_npy=str(npy), cache_json=str(js))
    if empty and time.time() - mtime > EMPTY_FILE_GRACE_S:
        info.error = "пустой файл (0 байт)"
        info.writing = False
    meta = _read_meta(js)
    if meta and _meta_matches(meta, path, npy):
        info.fs = float(meta["fs"])
        info.t0 = float(meta["t0"])
        info.n = int(meta["n"])
        info.complex = bool(meta.get("complex", False))
        info.cached = True
        info.cache_mtime = float(meta.get("created", 0.0))
        info.trigger = meta.get("trigger") or info.trigger
    elif suffix == ".npy":
        info.header["note"] = "частота дискретизации будет запрошена"
    ppath = preview_path(path, cache_dir)
    if ppath.exists():
        try:
            with np.load(ppath, allow_pickle=False) as d:
                if (int(d["source_size"]) == size
                        and abs(float(d["source_mtime"]) - mtime) < 1e-6):
                    info.fc = float(d["fc"])
        except (OSError, KeyError, ValueError):
            pass
    return info


def _read_meta(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _meta_matches(meta: dict[str, Any], path: Path, npy: Path) -> bool:
    try:
        size, mtime = _file_stat(path)
    except OSError:
        return False
    if int(meta.get("version", -1)) != CACHE_VERSION:
        return False
    if not Path(npy).exists():
        return False
    if int(meta.get("source_size", -1)) != size:
        return False
    if abs(float(meta.get("source_mtime", 0.0)) - mtime) > 1e-6:
        return False
    if str(meta.get("source", "")) and Path(meta["source"]).resolve() != Path(path).resolve():
        return False
    return True


def _read_text(path: Path, header: dict[str, Any], fs_hint: float | None,
               progress: Progress) -> tuple[np.ndarray, float, float, bool, dict[str, Any]]:
    import pandas as pd

    skip = int(header.get("data_start", 0))
    delim = header.get("delimiter")
    ncols = int(header.get("ncols", 1))
    usecols = [0, 1] if ncols >= 2 else [0]
    if progress:
        progress(0.05, f"Чтение {path.name} …")
    if delim == ",":
        df = pd.read_csv(path, skiprows=skip, header=None, usecols=usecols,
                         sep=",", engine="c", dtype=np.float64)
    elif delim == "\t":
        df = pd.read_csv(path, skiprows=skip, header=None, usecols=usecols,
                         sep="\t", engine="c", dtype=np.float64)
    elif delim == ";":
        df = pd.read_csv(path, skiprows=skip, header=None, usecols=usecols,
                         sep=";", engine="c", dtype=np.float64)
    else:
        df = pd.read_csv(path, skiprows=skip, header=None, usecols=usecols,
                         sep=r"\s+", engine="python", dtype=np.float64)
    if progress:
        progress(0.55, "Разбор столбцов …")
    if df.shape[1] >= 2:
        t = df.iloc[:, 0].to_numpy(dtype=np.float64, copy=True)
        x = df.iloc[:, 1].to_numpy(dtype=np.float32, copy=True)
    else:
        t = None
        x = df.iloc[:, 0].to_numpy(dtype=np.float32, copy=True)
    del df
    if t is not None:
        if t.size < 2:
            raise ValueError("в файле меньше двух отсчётов")
        diffs = np.diff(t)
        if float(np.median(diffs)) < 0:
            t = t[::-1].copy()
            x = x[::-1].copy()
            diffs = np.diff(t)
        dt = float((t[-1] - t[0]) / (t.size - 1))
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("не удалось определить шаг времени")
        fs = 1.0 / dt
        t0 = float(t[0])
        step = max(1, t.size // 200_000)
        dev = np.abs(np.diff(t[::step]) - dt) / dt if t.size > 2 else np.zeros(1)
        if float(np.max(dev)) > 0.05:
            header["time_warning"] = "столбец времени неравномерный"
    else:
        if fs_hint is None:
            raise ValueError(
                "в файле один столбец и частота дискретизации неизвестна — "
                "укажите её в параметрах (поле fs)"
            )
        fs = float(fs_hint)
        t0 = 0.0
    return x, float(fs), t0, False, header


def _read_npy(path: Path, fs_hint: float | None) -> tuple[np.ndarray, float, float, bool]:
    arr = np.load(path, mmap_mode="r")
    t0 = 0.0
    if arr.ndim >= 2:
        if arr.shape[1] < 2:
            arr = arr.ravel()
        else:
            t = np.asarray(arr[:, 0], dtype=np.float64)
            x = np.asarray(arr[:, 1])
            dt = (t[-1] - t[0]) / (t.size - 1)
            t0 = float(t[0])
            if not dt > 0:
                raise ValueError("некорректный столбец времени в .npy")
            x = x.astype(np.complex64 if np.iscomplexobj(x) else np.float32)
            return np.ascontiguousarray(x), 1.0 / float(dt), t0, bool(np.iscomplexobj(x))
    arr = np.asarray(arr).ravel()
    if fs_hint is None:
        raise ValueError("для .npy укажите частоту дискретизации (поле fs)")
    complex_input = bool(np.iscomplexobj(arr))
    x = arr.astype(np.complex64 if complex_input else np.float32)
    return np.ascontiguousarray(x), float(fs_hint), t0, complex_input


def _read_wav(path: Path) -> tuple[np.ndarray, float, float, bool]:
    from scipy.io import wavfile
    fs, data = wavfile.read(path)
    data = data.astype(np.float64)
    if data.ndim > 1:
        data = data[:, 0]
    peak = float(np.max(np.abs(data))) or 1.0
    x = (data / peak).astype(np.float32)
    return x, float(fs), 0.0, False


def prepare(path: Path, fs_hint: float | None, cache_dir: Path,
            progress: Progress = None, stop: Stop = None, force: bool = False) -> RecordInfo:
    """Прочитать запись и положить в кэш. Возвращает актуальную карточку."""
    path = Path(path)
    npy, js = cache_paths(path, cache_dir)
    info = probe(path, cache_dir)
    if info.cached and not force:
        return info
    if info.writing:
        raise ValueError("файл ещё дописывается — обновите список и повторите позже")
    try:
        size_before, mtime_before = _file_stat(path)
    except OSError as exc:
        raise ValueError(f"файл недоступен: {exc}") from exc
    if progress:
        progress(0.01, f"Подготовка {path.name} …")
    header = scan_header(path) if path.suffix.lower() in TEXT_SUFFIXES else {"data_start": 0}
    if path.suffix.lower() in TEXT_SUFFIXES:
        x, fs, t0, complex_input, header = _read_text(path, header, fs_hint, progress)
    elif path.suffix.lower() == ".npy":
        x, fs, t0, complex_input = _read_npy(path, fs_hint)
    elif path.suffix.lower() == ".wav":
        x, fs, t0, complex_input = _read_wav(path)
    else:
        raise ValueError(f"формат {path.suffix} не поддерживается")
    # Если файл дописывался во время чтения (осциллограф продолжает запись),
    # полученные данные обрезаны — такой кэш сохранять нельзя.
    try:
        size_after, mtime_after = _file_stat(path)
    except OSError as exc:
        raise ValueError(f"файл исчез во время чтения: {exc}") from exc
    if (size_after, mtime_after) != (size_before, mtime_before):
        raise ValueError("файл ещё дописывается — обновите список и повторите позже")
    check_stop(stop)
    if x.size < 16:
        raise ValueError("слишком короткая запись")
    if not np.all(np.isfinite(x[: min(x.size, 1_000_000)])):
        raise ValueError("в сигнале есть NaN/Inf")
    if progress:
        progress(0.78, f"Запись кэша ({x.size:,} отсчётов) …".replace(",", " "))
    npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_name(f"{npy.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, np.ascontiguousarray(x))
    os.replace(tmp, npy)
    size, mtime = _file_stat(path)
    meta = {
        "version": CACHE_VERSION,
        "source": str(path.resolve()),
        "source_size": size,
        "source_mtime": mtime,
        "fs": float(fs),
        "t0": float(t0),
        "n": int(x.size),
        "complex": bool(complex_input),
        "trigger": header.get("trigger"),
        "header": {k: v for k, v in header.items()
                   if k in ("instrument", "segments", "delimiter", "ncols", "time_warning")},
        "created": time.time(),
    }
    tmp_js = js.with_name(js.name + ".tmp")
    tmp_js.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp_js, js)
    if progress:
        progress(1.0, "Готово")
    return probe(path, cache_dir)


def open_signal(info: RecordInfo) -> np.ndarray:
    if not info.cache_npy or not Path(info.cache_npy).exists():
        raise FileNotFoundError("нет кэша сигнала — сначала подготовьте запись")
    return np.load(info.cache_npy, mmap_mode="r")


def build_preview(info: RecordInfo, cache_dir: Path, progress: Progress = None,
                  stop: Stop = None, force: bool = False) -> dict[str, Any]:
    """Огибающая, обзорный спектр и оценка несущей; кэшируется в npz."""
    if not info.cached or not info.cache_npy:
        raise ValueError("запись ещё не в кэше")
    ppath = preview_path(Path(info.path), cache_dir)
    if ppath.exists() and not force:
        try:
            with np.load(ppath, allow_pickle=False) as d:
                if (int(d["version"]) == PREVIEW_VERSION
                        and int(d["source_size"]) == info.source_size
                        and abs(float(d["source_mtime"]) - info.source_mtime) < 1e-6):
                    return _preview_dict(d)
        except (OSError, KeyError, ValueError):
            pass
    if progress:
        progress(0.15, "Огибающая и спектр …")
    x = open_signal(info)
    check_stop(stop)
    fc = spectra.estimate_carrier(x, info.fs or 0.0)
    if progress:
        progress(0.55, "Спектр Уэлча …")
    stats = spectra.signal_stats(x)
    env_t, env_min, env_max, env_mean = spectra.envelope(
        x, info.fs or 1.0, info.t0, bins=4000)
    check_stop(stop)
    f, pdb = spectra.welch_psd(x, info.fs or 1.0)
    if progress:
        progress(0.9, "Сохранение превью …")
    ppath.parent.mkdir(parents=True, exist_ok=True)
    tmp = ppath.with_name(f"{ppath.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        tmp,
        version=np.int64(PREVIEW_VERSION),
        source_size=np.int64(info.source_size),
        source_mtime=np.float64(info.source_mtime),
        fc=np.float64(fc),
        fs=np.float64(info.fs or 0.0),
        t0=np.float64(info.t0),
        stats=np.array(json.dumps(stats), dtype="U"),
        env_t=env_t, env_min=env_min, env_max=env_max, env_mean=env_mean,
        f=f, psd_db=pdb,
    )
    os.replace(tmp, ppath)
    if progress:
        progress(1.0, "Готово")
    with np.load(ppath, allow_pickle=False) as d:
        return _preview_dict(d)


def _preview_dict(d) -> dict[str, Any]:
    return {
        "fc": float(d["fc"]),
        "fs": float(d["fs"]),
        "t0": float(d["t0"]),
        "stats": json.loads(str(d["stats"])),
        "env_t": d["env_t"].copy(),
        "env_min": d["env_min"].copy(),
        "env_max": d["env_max"].copy(),
        "env_mean": d["env_mean"].copy(),
        "f": d["f"].copy(),
        "psd_db": d["psd_db"].copy(),
    }


def scan_folder(data_dir: Path, cache_dir: Path,
                progress: Progress = None, stop: Stop = None) -> list[RecordInfo]:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return []
    paths: list[Path] = []
    try:
        for path in data_dir.rglob("*"):
            check_stop(stop)  # большой каталог можно прервать на полпути
            paths.append(path)
    except OSError:
        pass
    paths.sort()
    total = max(1, len(paths))
    records: list[RecordInfo] = []
    for i, path in enumerate(paths):
        check_stop(stop)
        if progress and i and i % 25 == 0:
            progress(0.05 + 0.9 * i / total, f"Просмотр папки: {i} из {len(paths)}…")
        if not path.is_file() or path.suffix.lower() not in config.SUPPORTED_SUFFIXES:
            continue
        if any(part.startswith(".") for part in path.relative_to(data_dir).parts):
            continue
        name = path.name.lower()
        if name.endswith("_density.csv") or ".phase." in name:
            continue  # экспортированные результаты, а не сырые записи
        try:
            records.append(probe(path, cache_dir))
        except Exception as exc:  # noqa: BLE001 — битый файл не должен ронять список
            records.append(RecordInfo(path=str(path), stem=path.stem,
                                      channel=channel_from_name(path.stem),
                                      shot=shot_from_name(path.stem),
                                      suffix=path.suffix.lower(), error=str(exc)))
    records.sort(key=lambda r: (r.shot.lower(), r.channel or r.stem.lower(), r.stem.lower()))
    if progress:
        progress(1.0, f"Найдено записей: {len(records)}")
    return records
