"""Two draft filter stages, their active state and help in one tool page."""
from math import isfinite

import numpy as np
from PySide6.QtCore import QSignalBlocker, Signal, Qt
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QPushButton, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from segd_imager.render.field_filter import (FILTER_NAMES, FieldFilter, FilterRecipe, design_filter,
                                            response_amplitude, validate_recipe)
from segd_imager.ui.filterhelp import FilterInfo
from segd_imager.ui.spectrum import SpectrumPlot


COSINE_DEFAULTS = (10., 15., 180., 240.)


def sampling_intervals(traces):
    return tuple(sorted({trace.dt for trace in traces
                         if trace.timing_known and trace.nsamples and isfinite(trace.dt) and trace.dt > 0}))


def filter_sampling_error(recipe, intervals):
    for number, stage in enumerate((recipe.first, recipe.second), 1):
        if stage is None or stage.mode == 'dc':
            continue
        for dt in intervals:
            try:
                design_filter(stage, dt)
            except ValueError as error:
                return f'{number}. filtre · Δt {dt * 1000:g} ms · {error}'
    return None


class FilterStageEditor(QGroupBox):
    changed = Signal()

    def __init__(self, number):
        super().__init__(f'{number}. filtre')
        self.mode = QComboBox()
        self.mode.setAccessibleName(f'{number}. filtre türü')
        self.mode.addItem('Off', 'off')
        for key, label in FILTER_NAMES.items():
            self.mode.addItem(label, key)

        cutoff = self._frequency(40.)
        center = self._frequency(50.)
        self.cosine_corners = tuple(self._frequency(value) for value in COSINE_DEFAULTS)
        self._frequencies = {
            'off': (), 'dc': (), 'cosine': self.cosine_corners,
            'lowpass': (cutoff,), 'highpass': (cutoff,),
            'bandpass': (self._frequency(10.), self._frequency(180.)),
            'narrowband': (center, self._frequency(4.)), 'notch': (center,),
        }
        self.order = QSpinBox()
        self.order.setRange(1, 8)
        self.order.setValue(4)
        self.q = self._frequency(30.)
        self.q.setMaximum(10000.)
        self.form = QFormLayout(self)
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.form.addRow(self.mode)
        self._rows = {
            cutoff: 'Cutoff (Hz)', self._frequencies['bandpass'][0]: 'Low Cutoff (Hz)',
            self._frequencies['bandpass'][1]: 'High Cutoff (Hz)', center: 'Center (Hz)',
            self._frequencies['narrowband'][1]: 'Bandwidth (Hz)', self.order: 'Order (N)', self.q: 'Notch Q',
        }
        self._rows.update(zip(self.cosine_corners, ('f1 · Low Stop (Hz)', 'f2 · Passband Start (Hz)',
                                                     'f3 · Passband End (Hz)', 'f4 · High Stop (Hz)')))
        for field, label in self._rows.items():
            field.setAccessibleName(f'{number}. filtre · {label}')
            field.setKeyboardTracking(False)
            field.valueChanged.connect(lambda _value: self.changed.emit())
            self.form.addRow(label, field)
        self.mode.currentIndexChanged.connect(self._refresh_rows)
        self._refresh_rows()

    @staticmethod
    def _frequency(value):
        field = QDoubleSpinBox()
        field.setRange(.01, 100000.)
        field.setDecimals(2)
        field.setValue(value)
        return field

    def _refresh_rows(self):
        mode = self.mode.currentData()
        visible = set(self._frequencies[mode])
        if mode == 'notch':
            visible.add(self.q)
        elif mode not in ('off', 'dc', 'cosine'):
            visible.add(self.order)
        for field in self._rows:
            self.form.setRowVisible(field, field in visible)
        self.changed.emit()

    def settings(self):
        mode = self.mode.currentData()
        if mode == 'off':
            return None
        order = self.order.value() if mode not in ('dc', 'cosine', 'notch') else None
        return FieldFilter(mode, tuple(field.value() for field in self._frequencies[mode]),
                           order=order, q=self.q.value() if mode == 'notch' else None)

    def set_settings(self, settings):
        mode = settings.mode if settings is not None else 'off'
        with QSignalBlocker(self):
            self.mode.setCurrentIndex(self.mode.findData(mode))
            if settings is not None:
                for field, value in zip(self._frequencies[mode], settings.frequencies_hz):
                    field.setValue(value)
                if settings.order is not None:
                    self.order.setValue(settings.order)
                if settings.q is not None:
                    self.q.setValue(settings.q)


class FilterControls:
    def __init__(self, owner, page):
        self.owner = owner
        self.applied = FilterRecipe()
        self.tabs = QTabWidget()
        self.tabs.setAccessibleName('Filtre ayarları ve bilgi')
        self.settings_page = QWidget()
        self.info = FilterInfo()
        self.tabs.addTab(self.settings_page, 'Ayarlar')
        self.tabs.addTab(self.info, 'i Bilgi')
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(10, 8, 10, 8)
        page_layout.addWidget(self.tabs)
        settings_layout = QVBoxLayout(self.settings_page)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        self.scroller = QScrollArea()
        self.scroller.setWidgetResizable(True)
        self.scroller.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        self.scroller.setWidget(body)
        settings_layout.addWidget(self.scroller, 1)
        layout = QVBoxLayout(body)
        hint = QLabel('Uygulama sırası 1 → 2. Off seçilen sıra atlanır.')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.first, self.second = FilterStageEditor(1), FilterStageEditor(2)
        layout.addWidget(self.first)
        layout.addWidget(self.second)
        self.apply_button = QPushButton('Görünüme uygula')
        self.apply_button.setObjectName('primary')
        self.apply_button.clicked.connect(self.apply)
        self.off_button = owner.command_actions.button(owner.command_actions.band_off_dc_on)
        for button in (self.apply_button, self.off_button):
            button.setStyleSheet('QPushButton { padding: 6px 8px; } '
                                 'QPushButton:disabled { color: #8795a2; background: #eff3f7; border-color: #dbe4ed; }')
        self.preset = QComboBox()
        self.preset.setAccessibleName('50 Hz saha filtresi ön ayarları')
        self.preset.addItem('50 Hz ön ayarı…', None)
        self.preset.addItem(f'50 Hz · {FILTER_NAMES["narrowband"]}', FieldFilter('narrowband', (50., 4.), order=4))
        self.preset.addItem('50 Hz · Notch', FieldFilter('notch', (50.,), q=30.))
        self.preset.activated.connect(self._select_preset)
        layout.addWidget(self.preset)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        self.feedback.setStyleSheet('color: #9b492d;')
        self.active = QLabel()
        self.active.setWordWrap(True)
        self.active.setStyleSheet('color: #48677e; font-size: 9pt;')
        footer = QVBoxLayout()
        footer.setContentsMargins(8, 3, 8, 8)
        footer.setSpacing(4)
        footer.addWidget(self.active)
        footer.addWidget(self.feedback)
        self._row(footer, self.apply_button, self.off_button)
        settings_layout.addLayout(footer)
        self.compare_button = QPushButton('Ham / filtreli')
        self.compare_button.setToolTip('Aynı ham P98 referansıyla karşılaştır.')
        self.compare_button.clicked.connect(owner.open_field_comparison)
        self.raw_spectrum_button = QPushButton('Ham spektrum')
        self.raw_spectrum_button.clicked.connect(owner.show_raw_spectrum)
        self._row(layout, self.compare_button, self.raw_spectrum_button)

        self.response_toggle = QPushButton('Frekans cevabı')
        self.response_toggle.setCheckable(True)
        layout.addWidget(self.response_toggle)
        self.response_page = QWidget()
        response_layout = QVBoxLayout(self.response_page)
        response_layout.setContentsMargins(0, 0, 0, 0)
        self.rate = QComboBox()
        self.rate.setAccessibleName('Cevap grafiğinin örnekleme frekansı')
        self.plot = SpectrumPlot()
        self.plot.setMinimumHeight(120)
        self.plot.setAccessibleName('Birleşik filtre genlik cevabı Hz ve dB')
        note = QLabel('İdeal birleşik genlik · Hz / dB. Gri iz uçlarında dikkat, turuncu bölgelerde filtre uygulanamadı.')
        note.setWordWrap(True)
        for widget in (self.rate, self.plot, note):
            response_layout.addWidget(widget)
        layout.addWidget(self.response_page)
        self.response_page.hide()
        layout.addStretch(1)
        self._response_key = None
        self._draft_modes = ('off', 'off')
        self.rate.currentIndexChanged.connect(self._draw_response)
        self.response_toggle.toggled.connect(self._toggle_response)
        self.first.changed.connect(self._draft_changed)
        self.second.changed.connect(self._draft_changed)
        for editor in (self.first, self.second):
            editor.mode.activated.connect(lambda index, combo=editor.mode: self.info.select_method(combo.itemData(index)))
        self.tabs.currentChanged.connect(self._tab_changed)
        self.set_draft(self.applied)
        self.refresh()

    @staticmethod
    def _row(layout, *buttons):
        row = QHBoxLayout()
        for button in buttons:
            row.addWidget(button)
        layout.addLayout(row)

    def intervals(self):
        if self.owner.selected is not None:
            return self.owner._scope_intervals
        preview = self.owner.waveform.preview
        return sampling_intervals(preview.traces) if preview else ()

    def draft(self):
        return FilterRecipe(self.first.settings(), self.second.settings())

    def set_draft(self, recipe):
        self.first.set_settings(recipe.first)
        self.second.set_settings(recipe.second)
        self._draft_changed()

    def _draft_changed(self):
        recipe = self.draft()
        modes = tuple(step.mode if step is not None else 'off' for step in (recipe.first, recipe.second))
        changed_mode = next((mode for mode, previous in zip(modes, self._draft_modes) if mode != previous), None)
        self._draft_modes = modes
        if changed_mode is not None:
            self.info.select_method(changed_mode)
        try:
            validate_recipe(recipe)
        except ValueError as error:
            self.feedback.setText(str(error))
            self.apply_button.setEnabled(False)
        else:
            self.feedback.clear()
            self.apply_button.setEnabled(recipe != self.applied)
        if self.tabs.currentWidget() is self.info:
            self.info.refresh(recipe, self.intervals())

    def apply(self):
        self.owner.apply_filter_recipe(self.draft())

    def disable_all(self):
        self.owner.band_off_dc_on()

    def _select_preset(self):
        choice = self.preset.currentData()
        if choice is not None:
            self.set_draft(FilterRecipe(choice))
        self.preset.setCurrentIndex(0)

    def _tab_changed(self):
        if self.tabs.currentWidget() is self.info:
            self.info.refresh(self.draft(), self.intervals())

    def refresh(self):
        wave = self.owner.waveform
        recipe = self.applied
        label = ' → '.join(step.label() if step else 'Off' for step in (recipe.first, recipe.second))
        issue = self.owner._filter_scope_error
        if issue:
            dc = ' · DC Removal etkin' if recipe.center_dc else ''
            text = f'Frekans filtresi bekliyor{dc}\n{issue}'
        else:
            text = 'Etkin · ' + label
        scope = self.owner.processing_scope_text()
        if scope:
            text += '\n' + scope
        result = wave.field_filter_result
        status = wave.display_status if wave.preview else {}
        if status.get('error'):
            text += '\n' + status['error']
        elif result is not None and result.status['design_errors']:
            text += '\n' + result.status['design_errors'][0]
        if status.get('skipped_samples'):
            text += f"\n{status['skipped_samples']} örneğe filtre uygulanamadı."
        self.active.setText(text)
        self.active.setToolTip(text)
        self.owner.command_actions.refresh()
        for button in (self.compare_button, self.raw_spectrum_button):
            button.setEnabled(wave.has_timed_samples)
        if self.tabs.currentWidget() is self.info:
            self.info.refresh(self.draft(), self.intervals())
        if self.response_toggle.isChecked():
            self._refresh_response()

    def _toggle_response(self, expanded):
        self.response_page.setVisible(expanded)
        if expanded:
            self._refresh_response()

    def _refresh_response(self):
        intervals = self.intervals() if self.applied.spectral else ()
        key = (self.applied.spectral, intervals)
        if key == self._response_key:
            return
        self._response_key = key
        selected = self.rate.currentData()
        with QSignalBlocker(self.rate):
            self.rate.clear()
            for dt in intervals:
                self.rate.addItem(f'fₛ {1/dt:g} Hz · Nyquist {.5/dt:g} Hz', dt)
            if self.rate.findData(selected) >= 0:
                self.rate.setCurrentIndex(self.rate.findData(selected))
        self.rate.setEnabled(self.rate.count() > 1)
        self._draw_response()

    def _draw_response(self):
        dt = self.rate.currentData()
        self.plot.curves = None
        self.plot.caption = 'Cevap için etkin frekans filtresi ve örnekleme aralığı gerekli.'
        if dt is not None:
            try:
                designs = [design_filter(step, dt) for step in self.applied.spectral]
            except ValueError as error:
                self.plot.caption = str(error)
            else:
                nyquist = .5 / dt
                points = [np.linspace(0., nyquist, 801), *(d.response_points_hz for d in designs)]
                for step in self.applied.spectral:
                    if step.mode == 'notch':
                        center = step.frequencies_hz[0]
                        span = 3 * center / step.q
                        points.append(np.linspace(max(0., center - span), min(nyquist, center + span), 121))
                frequencies = np.unique(np.concatenate(points))
                amplitude = np.prod([response_amplitude(d, frequencies) for d in designs], axis=0)
                self.plot.curves = (frequencies, None, 20 * np.log10(np.clip(amplitude, 1e-5, 1.)))
        self.plot.update()
