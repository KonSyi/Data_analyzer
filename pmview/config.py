"""Настройки, пути и параметры расчётов PMViewer."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
DATA_DIR = ROOT_DIR / "Data"
CACHE_DIR = ROOT_DIR / "cache"
RESULTS_DIR = ROOT_DIR / "Results"
SETTINGS_PATH = ROOT_DIR / "settings.json"
README_PATH = ROOT_DIR / "README.md"

APP_NAME = "PMViewer"
APP_TITLE = "PMViewer — просмотр и обработка сигналов с фазовой модуляцией"
APP_VERSION = "1.2.2"
# Версия раскладки правой панели. При её изменении сохранённый window_state
# сбрасывается, иначе старые размеры доков могут накладывать панели друг на
# друга после добавления/удаления элементов интерфейса.
LAYOUT_VERSION = 2

# Соответствие каналов и длин волн зондирования (можно менять в интерфейсе).
CHANNEL_WAVELENGTHS_NM: dict[str, float] = {
    "C1": 532.00,
    "C2": 532.00,
    "C3": 1550.12,
    "C4": 1550.12,
}
CHANNEL_CARRIER_HZ: dict[str, float] = {
    "C1": 100e6,
    "C2": 100e6,
    "C3": 40e6,
    "C4": 40e6,
}

SUPPORTED_SUFFIXES = {".csv", ".txt", ".dat", ".tsv", ".npy", ".wav"}


@dataclass
class DemodParams:
    """Параметры извлечения фазы из ВЧ-записи."""

    band: float = 10_000.0          # полоса модуляции, Гц
    low: float = 10.0               # нижняя граница полосы фазы, Гц (0 — только ФНЧ)
    order: int = 4                  # порядок Баттерворта
    oversample: float = 8.0         # во сколько раз частота фазы выше полосы
    fc_mode: str = "auto"           # "auto" | "manual"
    fc: float | None = None         # несущая вручную, Гц
    fs: float | None = None         # частота дискретизации, если не определяется из файла
    crop_start: float | None = None  # начало окна анализа, с (абсолютное время записи)
    crop_end: float | None = None    # конец окна анализа, с
    sign: float = 1.0               # -1 — инвертировать фазу
    detrend: bool = True            # убирать линейный тренд фазы (остаток несущей)

    def validate(self) -> None:
        if not self.band > 0:
            raise ValueError("Полоса модуляции должна быть положительной.")
        if self.low < 0:
            raise ValueError("Нижняя граница полосы не может быть отрицательной.")
        if self.low >= 0.9 * self.band:
            raise ValueError("Нижняя граница должна быть меньше 0.9 от полосы модуляции.")
        if not 1 <= int(self.order) <= 12:
            raise ValueError("Порядок фильтра должен быть от 1 до 12.")
        if self.oversample < 2.5:
            raise ValueError("Передискретизация должна быть не меньше 2.5 (лучше 8).")
        if self.fc_mode not in ("auto", "manual"):
            raise ValueError("Неизвестный режим выбора несущей.")
        if self.fc_mode == "manual" and (self.fc is None or self.fc <= 0):
            raise ValueError("Для ручного режима укажите несущую в МГц.")
        if self.crop_start is not None and self.crop_end is not None:
            if self.crop_end <= self.crop_start:
                raise ValueError("Конец окна анализа должен быть правее начала.")
        if self.sign not in (-1.0, 1.0):
            raise ValueError("Инверсия фазы должна быть ±1.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "DemodParams":
        data = data or {}
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass
class DensityParams:
    """Параметры двухцветной интерферометрии."""

    lambda1_nm: float = 532.00
    lambda2_nm: float = 1550.12
    ref_mode: str = "window"        # "window" | "median" | "none"
    ref_start: float | None = None  # с (абсолютное время)
    ref_end: float | None = None
    detrend: bool = False           # снимать линейный тренд, найденный в опорном окне
    smooth: int = 0                 # сглаживание Ne/dL, отсчётов (0 — выключено)
    sign1: float = 1.0
    sign2: float = 1.0
    gain1: float = 1.0
    gain2: float = 1.0

    def validate(self) -> None:
        if self.lambda1_nm <= 0 or self.lambda2_nm <= 0:
            raise ValueError("Длины волн должны быть положительными.")
        if abs(self.lambda1_nm - self.lambda2_nm) < 1e-6:
            raise ValueError("Длины волн каналов должны различаться.")
        if self.ref_mode not in ("window", "median", "none"):
            raise ValueError("Неизвестный способ привязки фазы.")
        if self.ref_mode == "window":
            if self.ref_start is None or self.ref_end is None:
                raise ValueError("Укажите окно привязки фазы.")
            if self.ref_end <= self.ref_start:
                raise ValueError("Конец окна привязки должен быть правее начала.")
        if self.detrend and self.ref_mode != "window":
            raise ValueError("Снимать тренд можно только по опорному окну.")
        if self.smooth < 0:
            raise ValueError("Сглаживание не может быть отрицательным.")
        if self.sign1 not in (-1.0, 1.0) or self.sign2 not in (-1.0, 1.0):
            raise ValueError("Инверсия фазы должна быть ±1.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "DensityParams":
        data = data or {}
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in allowed})


DEFAULT_SETTINGS: dict[str, Any] = {
    "version": 1,
    "data_dir": str(DATA_DIR),
    "cache_dir": str(CACHE_DIR),
    "results_dir": str(RESULTS_DIR),
    "theme": "light",
    "last_record": None,
    "demod": DemodParams().to_dict(),
    "density": DensityParams().to_dict(),
    "geometry": None,
    "window_state": None,
    "splitter_sizes": None,
    # 0 — сохранённой раскладки ещё нет (или она от старой версии)
    "layout_version": 0,
    "legacy_imported": False,
    # число процессов пакетного расчёта (None — выбрать автоматически)
    "workers": None,
}


def load_settings(path: Path = SETTINGS_PATH) -> dict[str, Any]:
    settings = dict(DEFAULT_SETTINGS)
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return settings
    if not isinstance(data, dict):
        return settings
    for key, value in data.items():
        if key in ("demod", "density") and isinstance(value, dict):
            settings[key] = {**settings[key], **value}
        else:
            settings[key] = value
    return settings


def save_settings(settings: dict[str, Any], path: Path = SETTINGS_PATH) -> None:
    text = json.dumps(settings, ensure_ascii=False, indent=2)
    tmp = Path(path).with_suffix(".json.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
