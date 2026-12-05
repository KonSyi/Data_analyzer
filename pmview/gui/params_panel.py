"""Панель параметров расчёта: демодуляция и двухцветная плотность."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from .. import batch, config, rawdata


def _short_date(value: str | None) -> str:
    if not value:
        return ""
    try:
        return datetime.fromisoformat(value).strftime("%d.%m %H:%M")
    except ValueError:
        return str(value)[:16]


def _spin(lo: float, hi: float, value: float, decimals: int,
          step: float, suffix: str = "") -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(lo, hi)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    if suffix:
        box.setSuffix(" " + suffix)
    box.setKeyboardTracking(False)
    return box


def _hbox(*widgets: QWidget) -> QWidget:
    holder = QWidget()
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    for widget in widgets:
        layout.addWidget(widget)
    return holder


class ParamsPanel(QWidget):
    demodRequested = Signal()
    demodAllRequested = Signal()
    demodNewRequested = Signal()
    densityRequested = Signal()
    pairChanged = Signal(str, str)
    refWindowChanged = Signal(float, float)
    cropFromSelectionRequested = Signal()
    refFromSelectionRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._info: rawdata.RecordInfo | None = None
        self._preview: dict[str, Any] | None = None
        self._runs: list[dict[str, Any]] = []
        self._shot = ""
        self._auto_channel: str | None = None
        self._loading = False
        self._ref_guard = False
        self._t0_ms = -5.0
        self._t1_ms = 1.4
        self._build()
        self.setMinimumWidth(330)

    # ---------- построение ----------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        source_box = QGroupBox("Источник")
        sl = QVBoxLayout(source_box)
        self.source_label = QLabel("Запись не выбрана")
        self.source_label.setWordWrap(True)
        self.source_label.setTextFormat(Qt.TextFormat.RichText)
        self.source_label.setObjectName("metrics")
        sl.addWidget(self.source_label)
        root.addWidget(source_box)

        demod_box = QGroupBox("Демодуляция (фаза)")
        form = QFormLayout(demod_box)
        form.setContentsMargins(6, 8, 6, 6)
        form.setSpacing(5)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.fc_mode = QComboBox()
        self.fc_mode.addItem("авто", "auto")
        self.fc_mode.addItem("вручную", "manual")
        self.fc_mode.setToolTip(
            "авто — максимум спектра, уточняется по наклону фазы; "
            "вручную — заданное значение, расчёт его не меняет")
        self.fc_mode.currentIndexChanged.connect(self._fc_mode_changed)
        self.fc_spin = _spin(1.0, 5000.0, 100.0, 6, 0.1, "МГц")
        self.fc_spin.setMaximumWidth(132)
        self.fc_spin.setToolTip(
            "Несущая. В авторежиме берётся максимум спектра и уточняется по "
            "фазе; в ручном режиме с заданным значением считается фаза и оно "
            "же записывается в результат.")
        self.fc_spin.valueChanged.connect(self._fc_value_changed)
        form.addRow("Несущая:", _hbox(self.fc_mode, self.fc_spin))

        self.band_spin = _spin(0.01, 2000.0, 10.0, 3, 1.0, "кГц")
        self.band_spin.setToolTip("Полоса фазовой модуляции. Спектр фазы подскажет, где она кончается.")
        form.addRow("Полоса:", self.band_spin)

        self.low_spin = _spin(0.0, 100000.0, 10.0, 1, 1.0, "Гц")
        self.low_spin.setToolTip("Нижняя граница полосы фазы: медленный дрейф ниже неё отфильтровывается. 0 — только ФНЧ.")
        form.addRow("Нижняя:", self.low_spin)

        self.order_spin = QSpinBox()
        self.order_spin.setRange(1, 10)
        self.order_spin.setValue(4)
        self.order_spin.setToolTip("Порядок фильтра Баттерворта (4 — как в старом скрипте).")
        form.addRow("Порядок:", self.order_spin)

        self.oversample_spin = _spin(2.5, 32.0, 8.0, 1, 1.0, "×")
        self.oversample_spin.setToolTip("Частота дискретизации фазы = передискретизация × полоса.")
        form.addRow("Передискр.:", self.oversample_spin)

        self.crop_all = QCheckBox("вся запись")
        self.crop_all.setChecked(True)
        self.crop_all.toggled.connect(self._crop_all_toggled)
        self.crop_start = _spin(-1e6, 1e6, 0.0, 4, 0.1, "мс")
        self.crop_end = _spin(-1e6, 1e6, 0.0, 4, 0.1, "мс")
        self.crop_start.setMaximumWidth(110)
        self.crop_end.setMaximumWidth(110)
        self.crop_btn = QPushButton("из выделения")
        self.crop_btn.setToolTip("Взять окно анализа из выделенного участка на графике сигнала")
        self.crop_btn.clicked.connect(self.cropFromSelectionRequested)
        crop_row = _hbox(self.crop_start, QLabel("…"), self.crop_end)
        form.addRow("Окно анализа:", self.crop_all)
        form.addRow("", crop_row)
        form.addRow("", self.crop_btn)

        self.detrend_check = QCheckBox("убрать тренд")
        self.detrend_check.setChecked(True)
        self.detrend_check.setToolTip("Убирает линейный уход фазы, оставшийся от неточной несущей.")
        form.addRow("", self.detrend_check)
        self.invert_check = QCheckBox("инвертировать")
        self.invert_check.setToolTip("Меняет знак фазы, если в схеме перепутаны I/Q.")
        form.addRow("", self.invert_check)

        self.btn_demod = QPushButton("Рассчитать фазу")
        self.btn_demod.setObjectName("primary")
        self.btn_demod.clicked.connect(self.demodRequested)
        self.btn_demod_all = QPushButton("Все записи")
        self.btn_demod_all.clicked.connect(self.demodAllRequested)
        self.btn_demod_new = QPushButton("Только новые")
        self.btn_demod_new.setToolTip(
            "Рассчитать записи, для которых ещё нет сохранённого расчёта фазы")
        self.btn_demod_new.clicked.connect(self.demodNewRequested)
        form.addRow(self.btn_demod, self.btn_demod_all)
        form.addRow(self.btn_demod_new)

        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, batch.max_workers())
        self.workers_spin.setValue(batch.auto_workers())
        self.workers_spin.setToolTip(
            "Сколько записей считать одновременно (в отдельных процессах).\n"
            "1 — последовательно. Число автоматически ограничивается свободной памятью."
        )
        form.addRow("Процессов:", self.workers_spin)
        root.addWidget(demod_box)

        dens_box = QGroupBox("Плотность (два цвета)")
        dform = QFormLayout(dens_box)
        dform.setContentsMargins(6, 8, 6, 6)
        dform.setSpacing(5)
        dform.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.combo_a = QComboBox()
        self.combo_a.setMinimumWidth(190)
        self.combo_b = QComboBox()
        self.combo_b.setMinimumWidth(190)
        self.combo_a.currentIndexChanged.connect(self._pair_changed)
        self.combo_b.currentIndexChanged.connect(self._pair_changed)
        self.lambda_a = _spin(100.0, 10000.0, 532.0, 2, 1.0, "нм")
        self.lambda_b = _spin(100.0, 10000.0, 1550.12, 2, 0.01, "нм")
        self.lambda_a.setMaximumWidth(120)
        self.lambda_b.setMaximumWidth(120)
        dform.addRow("Канал A:", self.combo_a)
        dform.addRow("λ A:", self.lambda_a)
        dform.addRow("Канал B:", self.combo_b)
        dform.addRow("λ B:", self.lambda_b)

        self.ref_mode = QComboBox()
        self.ref_mode.addItem("среднее в окне", "window")
        self.ref_mode.addItem("медиана записи", "median")
        self.ref_mode.addItem("без привязки", "none")
        self.ref_mode.currentIndexChanged.connect(self._ref_mode_changed)
        self.ref_start = _spin(-1e6, 1e6, 0.0, 4, 0.1, "мс")
        self.ref_end = _spin(-1e6, 1e6, 0.0, 4, 0.1, "мс")
        self.ref_start.setMaximumWidth(110)
        self.ref_end.setMaximumWidth(110)
        self.ref_btn = QPushButton("из выделения")
        self.ref_btn.clicked.connect(self.refFromSelectionRequested)
        self.ref_mode.setToolTip(
            "Как обнулить фазы перед расчётом: по участку без плазмы, по медиане "
            "или никак. Снятие тренда доступно только для режима «среднее в окне».")
        self.ref_start.valueChanged.connect(self._ref_spin_changed)
        self.ref_end.valueChanged.connect(self._ref_spin_changed)
        self.lambda_a.valueChanged.connect(self._update_density_enabled)
        self.lambda_b.valueChanged.connect(self._update_density_enabled)
        dform.addRow("Привязка:", self.ref_mode)
        dform.addRow("Окно:", _hbox(self.ref_start, QLabel("…"), self.ref_end))
        dform.addRow("", self.ref_btn)

        self.ref_detrend = QCheckBox("убрать тренд по окну")
        self.ref_detrend.setToolTip(
            "Вычитать из фаз линейный тренд, оценённый по опорному окну: "
            "базовая линия Ne и dL на участке без плазмы становится "
            "горизонтальной."
        )
        dform.addRow("", self.ref_detrend)

        self.smooth_spin = QSpinBox()
        self.smooth_spin.setRange(0, 501)
        self.smooth_spin.setValue(0)
        self.smooth_spin.setToolTip("Скользящее среднее по N_e и dL, отсчётов (0 — выключено).")
        dform.addRow("Сглаж.:", self.smooth_spin)

        calib = QGroupBox("Калибровка")
        calib.setCheckable(False)
        cg = QGridLayout(calib)
        cg.setContentsMargins(6, 6, 6, 6)
        cg.setSpacing(4)
        self.sign_a = QCheckBox("−A")
        self.sign_b = QCheckBox("−B")
        self.gain_a = _spin(0.001, 1000.0, 1.0, 4, 0.1)
        self.gain_b = _spin(0.001, 1000.0, 1.0, 4, 0.1)
        self.sign_a.setToolTip("Инверсия фазы канала A")
        self.sign_b.setToolTip("Инверсия фазы канала B")
        self.gain_a.setToolTip("Масштаб фазы канала A (калибровка)")
        self.gain_b.setToolTip("Масштаб фазы канала B (калибровка)")
        cg.addWidget(self.sign_a, 0, 0)
        cg.addWidget(self.gain_a, 0, 1)
        cg.addWidget(self.sign_b, 1, 0)
        cg.addWidget(self.gain_b, 1, 1)
        dform.addRow(calib)

        self.btn_density = QPushButton("Рассчитать плотность")
        self.btn_density.setObjectName("primary")
        self.btn_density.clicked.connect(self.densityRequested)
        dform.addRow(self.btn_density)
        root.addWidget(dens_box)

        self.note = QLabel(
            "Все результаты сохраняются в папку <b>Results</b> и сразу "
            "появляются на вкладке «Результаты»."
        )
        self.note.setWordWrap(True)
        self.note.setObjectName("hint")
        root.addWidget(self.note)
        root.addStretch(1)

        self._fc_mode_changed()
        self._crop_all_toggled(True)
        self._ref_mode_changed()
        self.combo_a.setEnabled(False)
        self.combo_b.setEnabled(False)
        self.btn_density.setEnabled(False)

    # ---------- источник ----------
    def set_source(self, info: rawdata.RecordInfo | None,
                   preview: dict[str, Any] | None = None) -> None:
        self._info = info
        self._preview = preview
        if info is None:
            self.source_label.setText("Запись не выбрана")
            return
        self._shot = info.shot
        dur = info.duration
        t0_ms = info.t0 * 1e3 if info.t0 else 0.0
        t1_ms = (info.t0 + dur) * 1e3 if dur else 1.0
        self._t0_ms, self._t1_ms = t0_ms, t1_ms
        for spin in (self.crop_start, self.crop_end, self.ref_start, self.ref_end):
            spin.setRange(min(t0_ms, t1_ms) - 1.0, max(t0_ms, t1_ms) + 1.0)
        self.crop_start.setValue(t0_ms)
        self.crop_end.setValue(t1_ms)
        if self.crop_all.isChecked():
            self._default_ref_window(t0_ms, t1_ms)
        fc = float((preview or {}).get("fc") or info.fc or 0.0)
        if fc > 0:
            self._show_auto_carrier(fc)
        self._refresh_source_label()
        self._update_density_enabled()

    def _refresh_source_label(self) -> None:
        """Подпись источника: f0 — несущая, с которой идёт работа.

        В авторежиме это автооценка (по спектру, после расчёта — уточнённая),
        в ручном — введённое пользователем значение.
        """
        if self._info is None:
            return
        manual = self.fc_mode.currentData() == "manual"
        if manual:
            fc = float(self.fc_spin.value() * 1e6)
        else:
            fc = float((self._preview or {}).get("fc") or self._info.fc or 0.0)
        self.source_label.setText(self._source_label_html(fc, manual))

    def _source_label_html(self, fc: float, manual: bool) -> str:
        info = self._info
        if info is None:
            return "Запись не выбрана"
        fs_txt = f"{info.fs / 1e9:.6f} ГГц" if info.fs else "—"
        dur = info.duration
        dur_txt = f"{dur * 1e3:.3f} мс" if dur else "—"
        n_txt = f"{info.n:,}".replace(",", " ") if info.n else "—"
        t0_ms = info.t0 * 1e3 if info.t0 else 0.0
        if fc > 0:
            fc_txt = f"{fc / 1e6:.6f} МГц" + (" (вручную)" if manual else "")
        else:
            fc_txt = "будет определена при загрузке"
        return (
            f"<b>{html.escape(info.channel or info.stem)}</b> · {html.escape(info.shot)}<br>"
            f"<span style='color:#8b95a5'>{html.escape(info.file.name)}</span><br>"
            f"f<sub>s</sub> {fs_txt} · {n_txt} отсч. · {dur_txt}<br>"
            f"t<sub>0</sub> {t0_ms:+.3f} мс · f<sub>0</sub> {fc_txt}"
        )

    def update_carrier(self, estimate: float) -> None:
        """Автооценка несущей, полученная расчётом (уточнённая по фазе).

        В авторежиме она показывается в поле несущей и в подписи источника.
        В ручном режиме поле и подпись остаются с заданным значением, а
        оценка запоминается: её покажет переключение на «авто».
        """
        estimate = float(estimate)
        if self._preview is None:
            self._preview = {}
        self._preview["fc"] = estimate
        self._show_auto_carrier(estimate)
        self._refresh_source_label()

    def set_preview(self, preview: dict[str, Any]) -> None:
        self._preview = preview
        if self._info is not None:
            self.set_source(self._info, preview)

    def _fc_value_changed(self) -> None:
        """Пользователь меняет несущую вручную — обновить подпись источника."""
        if self._loading:
            return
        if self.fc_mode.currentData() == "manual":
            self._refresh_source_label()

    def _show_auto_carrier(self, fc: float) -> None:
        """Показать автооценку несущей, не трогая ручное значение."""
        if self.fc_mode.currentData() == "manual":
            return
        if fc > 0:
            self._set_fc_value(fc)

    def _set_fc_value(self, fc: float) -> None:
        self._loading = True
        self.fc_spin.setValue(fc / 1e6)
        self._loading = False

    def _default_ref_window(self, t0_ms: float, t1_ms: float) -> None:
        length = max(1e-6, t1_ms - t0_ms)
        start = t0_ms + 0.05 * length
        end = t0_ms + 0.18 * length
        self._set_ref_spins(start, end, emit=False)

    # ---------- режимы ----------
    def _fc_mode_changed(self) -> None:
        manual = self.fc_mode.currentData() == "manual"
        self.fc_spin.setEnabled(manual)
        if not manual and self._preview:
            fc = float(self._preview.get("fc") or 0.0)
            if fc > 0:
                self._set_fc_value(fc)
        self._refresh_source_label()

    def _crop_all_toggled(self, checked: bool) -> None:
        self.crop_start.setEnabled(not checked)
        self.crop_end.setEnabled(not checked)

    def _ref_mode_changed(self) -> None:
        window = self.ref_mode.currentData() == "window"
        self.ref_start.setEnabled(window)
        self.ref_end.setEnabled(window)
        self.ref_btn.setEnabled(window)
        self.ref_detrend.setEnabled(window)
        if window and not self._loading:
            try:
                start, end = self.ref_window_seconds()
            except ValueError:
                return
            self.refWindowChanged.emit(start, end)

    def _ref_spin_changed(self) -> None:
        if self._loading or self._ref_guard:
            return
        if self.ref_mode.currentData() != "window":
            return
        try:
            start, end = self.ref_window_seconds()
        except ValueError:
            return
        self.refWindowChanged.emit(start, end)

    # ---------- результаты фазы ----------
    def set_phase_runs(self, runs: list[dict[str, Any]], shot: str) -> None:
        self._runs = list(runs)
        self._shot = shot or self._shot
        if self._shot:
            candidates = [r for r in self._runs if r.get("shot") == self._shot]
        else:
            candidates = list(self._runs)
        candidates.sort(key=lambda r: str(r.get("created", "")), reverse=True)
        prev_a = self.combo_a.currentData()
        prev_b = self.combo_b.currentData()
        self._loading = True
        self.combo_a.clear()
        self.combo_b.clear()
        self.combo_a.addItem("— выберите —", None)
        self.combo_b.addItem("— выберите —", None)
        for run in candidates:
            channel = run.get("channel") or (run.get("channels") or ["?"])[0]
            band = (run.get("resolved") or {}).get("band") or (run.get("params") or {}).get("band")
            band_txt = f" · {float(band) / 1000:.3f} кГц" if band else ""
            label = f"{channel} · {_short_date(run.get('created'))}{band_txt}"
            if run.get("legacy"):
                label += " · старый"
            self.combo_a.addItem(label, run.get("id"))
            self.combo_b.addItem(label, run.get("id"))
        self.combo_a.setCurrentIndex(max(0, self.combo_a.findData(prev_a)))
        self.combo_b.setCurrentIndex(max(0, self.combo_b.findData(prev_b)))
        preferred = self._info.channel if self._info else None
        if self.combo_a.currentData() is None or preferred != self._auto_channel:
            self._auto_select(candidates)
        self._auto_channel = preferred
        self._loading = False
        self._update_density_enabled()
        self._apply_lambda_defaults()
        self._emit_pair()

    def _auto_select(self, runs: list[dict[str, Any]]) -> None:
        if not runs:
            return
        preferred = self._info.channel if self._info else None
        first = None
        for run in runs:
            if preferred and run.get("channel") == preferred:
                first = run
                break
        first = first or runs[0]
        self.combo_a.setCurrentIndex(self.combo_a.findData(first.get("id")))
        lam_a = self._channel_lambda(first.get("channel"))
        preferred_partner = {"C1": "C3", "C2": "C4", "C3": "C1", "C4": "C2"}
        second = next((r for r in runs
                       if r.get("channel") == preferred_partner.get(first.get("channel"))),
                      None)
        if second is None:
            for run in runs:
                channel = run.get("channel")
                if channel == first.get("channel"):
                    continue
                lam = self._channel_lambda(channel)
                if abs(lam - lam_a) > 1e-6:
                    second = run
                    break
        if second is None:
            second = next((r for r in runs if r.get("id") != first.get("id")), None)
        if second is not None:
            self.combo_b.setCurrentIndex(self.combo_b.findData(second.get("id")))

    @staticmethod
    def _channel_lambda(channel: str | None) -> float:
        return config.CHANNEL_WAVELENGTHS_NM.get(channel or "", 0.0)

    def _apply_lambda_defaults(self) -> None:
        run_a = self._run_by_id(self.combo_a.currentData())
        run_b = self._run_by_id(self.combo_b.currentData())
        if run_a is not None:
            lam = self._channel_lambda(run_a.get("channel"))
            if lam:
                self.lambda_a.setValue(lam)
        if run_b is not None:
            lam = self._channel_lambda(run_b.get("channel"))
            if lam:
                self.lambda_b.setValue(lam)

    def _run_by_id(self, run_id: str | None) -> dict[str, Any] | None:
        if not run_id:
            return None
        return next((r for r in self._runs if r.get("id") == run_id), None)

    def _pair_changed(self) -> None:
        if self._loading:
            return
        self._apply_lambda_defaults()
        self._update_density_enabled()
        self._emit_pair()

    def _emit_pair(self) -> None:
        pair = (self.combo_a.currentData() or "", self.combo_b.currentData() or "")
        if getattr(self, "_last_pair", None) == pair:
            return
        self._last_pair = pair
        self.pairChanged.emit(*pair)

    def _update_density_enabled(self) -> None:
        a = self.combo_a.currentData()
        b = self.combo_b.currentData()
        ok = bool(a and b and a != b)
        self.btn_density.setEnabled(ok)
        run_a = self._run_by_id(a)
        run_b = self._run_by_id(b)
        if ok and run_a and run_b:
            ch_a = run_a.get("channel")
            ch_b = run_b.get("channel")
            same_lambda = abs(self.lambda_a.value() - self.lambda_b.value()) < 1e-6
            if (ch_a and ch_b and ch_a == ch_b) or same_lambda:
                self.btn_density.setEnabled(False)
                self.btn_density.setToolTip("Каналы должны быть разными и с разными длинами волн.")
            else:
                self.btn_density.setToolTip("")

    def selected_run_ids(self) -> tuple[str | None, str | None]:
        return self.combo_a.currentData(), self.combo_b.currentData()

    # ---------- окна ----------
    def set_ref_window(self, start_s: float, end_s: float) -> None:
        self._set_ref_spins(start_s * 1e3, end_s * 1e3, emit=False)

    def select_run_for_channel(self, channel: str | None, run_id: str) -> None:
        """После расчёта подставить свежий результат канала в A или B."""
        index = self.combo_a.findData(run_id)
        if index < 0:
            return
        run_a = self._run_by_id(self.combo_a.currentData())
        run_b = self._run_by_id(self.combo_b.currentData())
        self._loading = True
        if run_a is not None and channel and run_a.get("channel") == channel:
            self.combo_a.setCurrentIndex(index)
        elif run_b is not None and channel and run_b.get("channel") == channel:
            self.combo_b.setCurrentIndex(index)
        else:
            self.combo_a.setCurrentIndex(index)
        self._loading = False
        self._apply_lambda_defaults()
        self._update_density_enabled()
        self._emit_pair()

    def _set_ref_spins(self, start_ms: float, end_ms: float, emit: bool) -> None:
        self._ref_guard = True
        self.ref_start.setValue(start_ms)
        self.ref_end.setValue(end_ms)
        self._ref_guard = False
        if emit:
            try:
                start, end = self.ref_window_seconds()
            except ValueError:
                return
            self.refWindowChanged.emit(start, end)

    def ref_window_seconds(self) -> tuple[float, float]:
        start = self.ref_start.value() * 1e-3
        end = self.ref_end.value() * 1e-3
        if end <= start:
            raise ValueError("Конец опорного окна должен быть правее начала.")
        return start, end

    def set_crop_window(self, start_s: float, end_s: float) -> None:
        self.crop_all.setChecked(False)
        self.crop_start.setValue(start_s * 1e3)
        self.crop_end.setValue(end_s * 1e3)

    # ---------- пакет ----------
    def batch_workers(self) -> int:
        """Сколько процессов запросил пользователь."""
        return int(self.workers_spin.value())

    def set_batch_workers(self, workers: int) -> None:
        maximum = int(self.workers_spin.maximum())
        self.workers_spin.setValue(max(1, min(int(workers), maximum)))

    # ---------- параметры ----------
    def demod_params(self) -> config.DemodParams:
        manual = self.fc_mode.currentData() == "manual"
        crop_all = self.crop_all.isChecked()
        params = config.DemodParams(
            band=float(self.band_spin.value() * 1e3),
            low=float(self.low_spin.value()),
            order=int(self.order_spin.value()),
            oversample=float(self.oversample_spin.value()),
            fc_mode="manual" if manual else "auto",
            fc=float(self.fc_spin.value() * 1e6) if manual else None,
            crop_start=None if crop_all else float(self.crop_start.value() * 1e-3),
            crop_end=None if crop_all else float(self.crop_end.value() * 1e-3),
            sign=-1.0 if self.invert_check.isChecked() else 1.0,
            detrend=bool(self.detrend_check.isChecked()),
        )
        params.validate()
        return params

    def density_params(self) -> config.DensityParams:
        mode = self.ref_mode.currentData() or "window"
        start = end = None
        if mode == "window":
            start, end = self.ref_window_seconds()
        params = config.DensityParams(
            lambda1_nm=float(self.lambda_a.value()),
            lambda2_nm=float(self.lambda_b.value()),
            ref_mode=mode,
            ref_start=start,
            ref_end=end,
            detrend=bool(self.ref_detrend.isChecked()) and mode == "window",
            smooth=int(self.smooth_spin.value()),
            sign1=-1.0 if self.sign_a.isChecked() else 1.0,
            sign2=-1.0 if self.sign_b.isChecked() else 1.0,
            gain1=float(self.gain_a.value()),
            gain2=float(self.gain_b.value()),
        )
        params.validate()
        return params

    def set_params(self, demod: dict[str, Any], density: dict[str, Any]) -> None:
        self._loading = True
        try:
            self.band_spin.setValue(float(demod.get("band", 10_000.0)) / 1e3)
            self.low_spin.setValue(float(demod.get("low", 10.0)))
            self.order_spin.setValue(int(demod.get("order", 4)))
            self.oversample_spin.setValue(float(demod.get("oversample", 8.0)))
            self.detrend_check.setChecked(bool(demod.get("detrend", True)))
            self.invert_check.setChecked(float(demod.get("sign", 1.0)) < 0)
            manual = demod.get("fc_mode") == "manual"
            self.fc_mode.setCurrentIndex(self.fc_mode.findData("manual" if manual else "auto"))
            if manual and demod.get("fc"):
                self.fc_spin.setValue(float(demod["fc"]) / 1e6)
            self.lambda_a.setValue(float(density.get("lambda1_nm", 532.0)))
            self.lambda_b.setValue(float(density.get("lambda2_nm", 1550.12)))
            mode = density.get("ref_mode", "window")
            self.ref_mode.setCurrentIndex(self.ref_mode.findData(mode))
            if density.get("ref_start") is not None and density.get("ref_end") is not None:
                self.ref_start.setValue(float(density["ref_start"]) * 1e3)
                self.ref_end.setValue(float(density["ref_end"]) * 1e3)
            self.ref_detrend.setChecked(bool(density.get("detrend", False)))
            self.smooth_spin.setValue(int(density.get("smooth", 0)))
            self.gain_a.setValue(float(density.get("gain1", 1.0)))
            self.gain_b.setValue(float(density.get("gain2", 1.0)))
            self.sign_a.setChecked(float(density.get("sign1", 1.0)) < 0)
            self.sign_b.setChecked(float(density.get("sign2", 1.0)) < 0)
        finally:
            self._loading = False
        self._fc_mode_changed()
        self._crop_all_toggled(self.crop_all.isChecked())
        self._ref_mode_changed()

    def set_enabled(self, enabled: bool) -> None:
        for widget in (self.fc_mode, self.fc_spin, self.band_spin, self.low_spin,
                       self.order_spin, self.oversample_spin, self.crop_all,
                       self.crop_start, self.crop_end, self.crop_btn,
                       self.detrend_check, self.invert_check,
                       self.btn_demod, self.btn_demod_all, self.btn_demod_new,
                       self.workers_spin,
                       self.combo_a, self.combo_b, self.lambda_a, self.lambda_b,
                       self.ref_mode, self.ref_start, self.ref_end, self.ref_btn,
                       self.ref_detrend,
                       self.smooth_spin, self.sign_a, self.sign_b,
                       self.gain_a, self.gain_b, self.btn_density):
            widget.setEnabled(enabled)
        if enabled:
            self._fc_mode_changed()
            self._crop_all_toggled(self.crop_all.isChecked())
            self._ref_mode_changed()
            self._update_density_enabled()
            self.fc_spin.setEnabled(self.fc_mode.currentData() == "manual")
