"""Floating trace header inspector and live sensor threshold table."""
from collections import Counter
import csv
from pathlib import Path
from threading import Event

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                              QPlainTextEdit, QPushButton, QSplitter, QTableView, QVBoxLayout)

from segd_imager.io.segd.reader import SegdError, read_trace_header
from segd_imager.io.segd.registry import SCHEMA as READER_SCHEMA
from segd_imager.qc.receiver_map import receiver_map_data
from segd_imager.qc.sensor_qc import (FIELDS, IDENTIFIERS, METRICS, SCHEMA, WIRED_DEFAULT_LIMIT_TEXT,
                                     WIRED_METRICS, classify,
                                     dead_channel_reason, limits_from_text, load_test_csv, measurement_values,
                                     recorder_status, seismic_channel_type, trace_identifiers,
                                     wired_header_metrics, zero_filled_seismic_traces)
from segd_imager.qc.sensor_qc_combinations import (COMBINATION_ALGORITHM_VERSION, combo_summary,
                                                  count_combinations, new_combo_counts)
from segd_imager.ui.dailysensorqc import DailySensorQCWindow
from segd_imager.ui.sensorqcratios import DEAD_CHANNEL_COLOR, LIMIT_OUTSIDE_COLOR, SensorRatioWindow
from segd_imager.ui.toolpanels import ToolWindow

STATUS = {'pass': 'Geçti', 'fail': 'Limit dışı', 'unknown': 'Bilinmiyor',
          'unconfigured': 'Limitsiz', 'warning': 'Uyarı', 'ambiguous': 'Birden fazla blok',
          'dead': 'Ölü kanal / İz yok'}
RECORDER = dict(STATUS, fail='Kaldı')
COLUMNS = ('Sıra', 'Scan', 'Set', 'İz no', 'Hat', 'İstasyon', 'Cihaz testi', 'Limit sonucu')
METRIC_ORDER = WIRED_METRICS + tuple(key for key in METRICS if key not in WIRED_METRICS)
DEAD_REASONS = {'no_samples': 'Başlıkta örnek sayısı sıfır',
                'zero_filled': 'Ham izin bütün örnekleri sıfır',
                'four_metrics': 'Dört ölçümün her biri sıfır veya etkin sınırın dışında'}
DEAD_LABELS = {'no_samples': 'İz yok', 'zero_filled': 'Ölü kanal · Sıfır iz',
               'four_metrics': 'Ölü kanal · QC kuralı'}


class SensorTable(QAbstractTableModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.record = self.measurements = None
        self.rows = []
        self.metric_keys = METRIC_ORDER
        self.wired = False
        self.dead_reasons = {}

    def reset(self, record, measurements, rows, metric_keys, wired, dead_reasons):
        self.beginResetModel()
        self.record, self.measurements, self.rows = record, measurements, rows
        self.metric_keys, self.wired = metric_keys, wired
        self.dead_reasons = dead_reasons
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(COLUMNS) + len(self.metric_keys)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            if section < len(COLUMNS):
                return COLUMNS[section]
            key = self.metric_keys[section - len(COLUMNS)]
            metric = METRICS[key]
            unit = self.measurements.noise_unit if key == 'noise_rms' and self.measurements else metric['unit']
            return f'{metric["label"]} [{unit or metric["unit"]}]'
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        ordinal, recorded, outcome = self.rows[index.row()]
        column = index.column()
        dead = self.dead_reasons.get(ordinal)
        if role == Qt.ItemDataRole.ToolTipRole and column == 7 and dead:
            return DEAD_REASONS[dead]
        if role == Qt.ItemDataRole.ForegroundRole and column in (6, 7):
            status = recorded if column == 6 else outcome
            return QColor({'pass': '#176841', 'fail': LIMIT_OUTSIDE_COLOR, 'warning': '#8a5b12',
                           'dead': DEAD_CHANNEL_COLOR}.get(status, '#5c6670'))
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        trace = self.record.traces[ordinal - 1]
        if column < len(COLUMNS):
            value = (ordinal, trace.scan_type, trace.channel_set, trace.number, trace.receiver_line,
                     trace.receiver_station, RECORDER[recorded], DEAD_LABELS.get(dead, STATUS[outcome]))[column]
        else:
            key = self.metric_keys[column - len(COLUMNS)]
            value = measurement_values(trace, self.measurements, ordinal, wired=self.wired).get(key)
        if value is None:
            return '—'
        return f'{value:.9g}' if isinstance(value, float) else value


class SensorQCWindow(ToolWindow):
    measurements_changed = Signal()

    def __init__(self, owner):
        super().__init__(owner, 'Sensör QC · İz Başlıkları')
        self.owner = owner
        self.record = self.measurements = None
        self.job = None
        self.signal_job = None
        self.signal_evidence = None
        self.signal_error = ''
        self.rule_error = ''
        self.ratio_window = None
        self.daily_window = None
        self.wired_noise_sources = {}
        self.wired_noise_limits = {}
        self.wired = False
        self._wired_limit_text = WIRED_DEFAULT_LIMIT_TEXT.copy()
        self.rules = {}
        self.counts = Counter()
        self.recorder_counts = Counter()
        self.dead_reasons = {}
        self.metric_counts = {}
        self.combination_counts = combo_summary({}, 0)
        self.resize(1240, 760)
        layout = QVBoxLayout(self)
        self.context = QLabel()
        self.context.setTextFormat(Qt.TextFormat.PlainText)
        self.context.setWordWrap(True)
        self.ratio_button = QPushButton('Atış QC…')
        self.ratio_button.clicked.connect(self.show_ratios)
        self.daily_button = QPushButton('Günlük QC…')
        self.daily_button.clicked.connect(self.show_daily)
        heading = QHBoxLayout()
        heading.addWidget(self.context, 1)
        heading.addWidget(self.ratio_button)
        heading.addWidget(self.daily_button)
        layout.addLayout(heading)
        actions = QHBoxLayout()
        self.import_button = QPushButton('Test CSV aç…')
        self.template_button = QPushButton('CSV şablonu…')
        self.clear_button = QPushButton('Başlık ölçümlerine dön')
        for button, handler in ((self.import_button, self.choose_csv), (self.template_button, self.save_template),
                                (self.clear_button, self.clear_measurements)):
            button.clicked.connect(handler)
            actions.addWidget(button)
        actions.addStretch(1)
        self.scope = QComboBox()
        self.scope.addItem('Sismik izler', 'seismic')
        self.scope.addItem('Tüm izler', 'all')
        self.scope.currentIndexChanged.connect(self.refresh)
        self.filter = QComboBox()
        for label, key in (('Tüm sonuçlar', 'all'), ('Limitleri geçen', 'pass'), ('Limit dışı', 'fail'),
                           ('Eksik ölçüm', 'unknown'), (STATUS['dead'], 'dead'),
                           ('Cihaz uyarısı veya hatası', 'recorder')):
            self.filter.addItem(label, key)
        self.filter.currentIndexChanged.connect(self.refresh)
        actions.addWidget(self.scope)
        actions.addWidget(self.filter)
        layout.addLayout(actions)
        grid = QGridLayout()
        for column, heading in enumerate(('Ölçüm', 'Alt sınır', 'Üst sınır', 'Ölçülen', 'Geçti',
                                           'Limit dışı', 'Bilinmiyor')):
            grid.addWidget(QLabel(heading), 0, column)
        self.inputs = {}
        self.metric_widgets = {}
        self.metric_stats = {}
        self.noise_label = QLabel()
        self.timer = QTimer(self, singleShot=True, interval=180)
        self.timer.timeout.connect(self.refresh)
        for row, key in enumerate(METRIC_ORDER, 1):
            spec = METRICS[key]
            label = self.noise_label if key == 'noise_rms' else QLabel(f'{spec["label"]} [{spec["unit"]}]')
            grid.addWidget(label, row, 0)
            pair = tuple(QLineEdit(placeholderText='Boş = sınır yok', maximumWidth=160) for _ in range(2))
            for column, field in enumerate(pair, 1):
                field.setAccessibleName(f'{spec["label"]} {"alt" if column == 1 else "üst"} sınır')
                if key == 'noise_rms':
                    field.textChanged.connect(self._remember_noise_limits)
                field.textChanged.connect(self.limits_changed)
                grid.addWidget(field, row, column)
            self.inputs[key] = pair
            stats = tuple(QLabel('—') for _ in range(4))
            self.metric_stats[key] = stats
            self.metric_widgets[key] = (label, *pair, *stats)
            for column, value in enumerate(stats, 3):
                grid.addWidget(value, row, column)
        grid.setColumnStretch(7, 1)
        layout.addLayout(grid)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.feedback = QLabel()
        self.feedback.setTextFormat(Qt.TextFormat.PlainText)
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        self.model = SensorTable(self)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        for column, width in enumerate((62, 55, 52, 62, 72, 82, 100, 147, 102, 162, 105, 112, 104, 150)):
            self.table.setColumnWidth(column, width)
        self.table.selectionModel().currentRowChanged.connect(self.show_header)
        self.header = QPlainTextEdit(readOnly=True)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.table)
        splitter.addWidget(self.header)
        splitter.setSizes([420, 160])
        layout.addWidget(splitter, 1)
        self.refresh()

    def _remember_noise_limits(self):
        # Record changes clear fields with signals blocked. Only explicit edits
        # can set or clear the threshold for this exact RMS unit.
        if not self.wired or not self.measurements or not self.measurements.noise_unit:
            return
        unit = self.measurements.noise_unit
        bounds = tuple(field.text().strip() for field in self.inputs['noise_rms'])
        if any(bounds):
            self.wired_noise_limits[unit] = (self.record.uid, bounds)
        else:
            self.wired_noise_limits.pop(unit, None)

    def _discard_noise_source(self):
        uid = self.record.uid
        source = self.wired_noise_sources.pop(uid, None)
        if source and self.wired_noise_limits.get(source.noise_unit, (None,))[0] == uid:
            del self.wired_noise_limits[source.noise_unit]

    def limits_changed(self):
        self.timer.start()
        if self.daily_window is not None:
            self.daily_window.inputs_changed()

    def set_record(self, record):
        if self.record is record:
            return
        if self.job is not None:
            _, cancel = self.job
            cancel.set()
            self.job = None
        if self.signal_job is not None:
            _, cancel = self.signal_job
            cancel.set()
            self.signal_job = None
        self.signal_evidence = None
        self.signal_error = ''
        next_wired = wired_header_metrics(record)
        next_source = self.wired_noise_sources.get(record.uid) if next_wired else None
        if self.wired and next_wired:
            old_unit = self.measurements.noise_unit if self.measurements else ''
            next_unit = next_source.noise_unit if next_source else ''
            if old_unit != next_unit:
                self.clear_limits(('noise_rms',))
        else:
            if self.wired:
                self._wired_limit_text = {key: tuple(field.text() for field in self.inputs[key])
                                          for key in WIRED_DEFAULT_LIMIT_TEXT}
            self.clear_limits()
            if next_wired:
                for key, bounds in self._wired_limit_text.items():
                    for field, text in zip(self.inputs[key], bounds, strict=True):
                        with QSignalBlocker(field):
                            field.setText(text)
        self.wired = next_wired
        self.record = record
        self.measurements = next_source
        if next_source and next_source.noise_unit in self.wired_noise_limits:
            uid, bounds = self.wired_noise_limits[next_source.noise_unit]
            if uid == record.uid:
                for field, text in zip(self.inputs['noise_rms'], bounds, strict=True):
                    with QSignalBlocker(field):
                        field.setText(text)
        self.measurements_changed.emit()
        if record is not None:
            seismic = seismic_channel_type(record)
            with QSignalBlocker(self.scope):
                if self.wired:
                    self.scope.setCurrentIndex(self.scope.findData('seismic'))
                elif not any(trace.channel_type == seismic for trace in record.traces):
                    self.scope.setCurrentIndex(self.scope.findData('all'))
        self.scope.setEnabled(not self.wired)
        self.feedback.clear()
        self.refresh()
        if self.isVisible() or (self.ratio_window is not None and self.ratio_window.isVisible()):
            self.verify_trace_samples()

    def show_ratios(self):
        if self.ratio_window is None:
            self.ratio_window = SensorRatioWindow(self.owner)
        self.update_ratios()
        self.ratio_window.show_tool()
        self.verify_trace_samples()

    def show_daily(self):
        if self.daily_window is None:
            self.daily_window = DailySensorQCWindow(self)
        self.daily_window.inputs_changed()
        self.daily_window.show_tool()

    def update_ratios(self):
        report = None
        if self.record is not None:
            report = self.report()
            report.update(ffid=self.record.ffid, filename=Path(self.record.path).name,
                          revision=self.record.revision, codec=self.record.format_code,
                          rule_error=self.rule_error, sample_error=self.signal_error)
        self.ratio_window.set_report(report)

    def clear_limits(self, keys=METRICS):
        for key in keys:
            for field in self.inputs[key]:
                with QSignalBlocker(field):
                    field.clear()

    def verify_trace_samples(self):
        record = self.record
        if self.owner._closing or record is None or self.signal_job is not None or self.signal_evidence is not None:
            return
        self.owner._token += 1
        token, cancel = self.owner._token, Event()
        self.signal_job = token, cancel
        self.signal_error = ''
        current = self.owner.waveform.preview
        self.refresh()
        self.owner._submit(token, lambda: zero_filled_seismic_traces(record, cancel, current),
                           self.signal_ready, cancel)

    def signal_ready(self, payload):
        token, result, error = payload
        if self.owner._closing or self.signal_job is None or token != self.signal_job[0]:
            return
        _, cancel = self.signal_job
        self.signal_job = None
        if cancel.is_set():
            self.refresh()
            if self.isVisible() or (self.ratio_window is not None and self.ratio_window.isVisible()):
                QTimer.singleShot(0, self.verify_trace_samples)
            return
        self.signal_evidence = result
        self.signal_error = error or ''
        self.refresh()

    def choose_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Sensör test ölçümleri', '', 'CSV (*.csv)')
        if path:
            self.import_csv(path)

    def import_csv(self, path):
        if self.record is None or self.job is not None:
            return
        record = self.record
        cancel = Event()
        self.owner._token += 1
        token = self.owner._token
        self.job = token, cancel
        self.feedback.setText('Test CSV okunuyor…')
        self.import_button.setEnabled(False)
        self.owner._submit(token, lambda: load_test_csv(path, record.uid, len(record.traces), cancel, traces=record.traces),
                           self.csv_ready, cancel)

    def csv_ready(self, payload):
        token, result, error = payload
        if self.owner._closing or self.job is None or token != self.job[0]:
            return
        self.job = None
        if error:
            self.feedback.setText(error)
        else:
            self.clear_limits(('noise_rms',) if self.wired else METRICS)
            self.measurements = result
            if self.wired:
                self._discard_noise_source()
                self.wired_noise_sources[self.record.uid] = result
            self.measurements_changed.emit()
            self.feedback.clear()
        self.refresh()

    def clear_measurements(self):
        if self.wired and self.record is not None:
            self._discard_noise_source()
        self.measurements = None
        self.measurements_changed.emit()
        self.clear_limits(('noise_rms',) if self.wired else METRICS)
        self.feedback.clear()
        self.refresh()

    def save_template(self):
        if self.record is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Sensör test CSV şablonu', 'sensor_test.csv', 'CSV (*.csv)')
        if not path:
            return
        target = Path(path)
        if target.suffix.casefold() != '.csv':
            target = target.with_suffix('.csv')
        try:
            with target.open('x', encoding='utf-8-sig', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                blanks = [''] * (len(FIELDS) - len(IDENTIFIERS) - 2)
                writer.writerows((self.record.uid, i, *trace_identifiers(trace), *blanks)
                                 for i, trace in enumerate(self.record.traces, 1))
            self.feedback.setText(f'Şablon yazıldı · {target.name}. Test referansı, birim ve ölçümleri doldurun.')
        except OSError as error:
            self.feedback.setText(f'Şablon yazılamadı · {error}')

    def refresh(self):
        self.timer.stop()
        current = self.table.currentIndex()
        selected = self.model.rows[current.row()][0] if current.isValid() else None
        self.rules, rule_error = {}, ''
        metric_keys = WIRED_METRICS if self.wired else METRIC_ORDER
        source = self.measurements
        noise_unit = source.noise_unit if source else ''
        self.noise_label.setText(f'Noise RMS [{noise_unit}]' if noise_unit else 'Noise · Bilinmiyor')
        for key, widgets in self.metric_widgets.items():
            for widget in widgets:
                widget.setVisible(key in metric_keys)
        for field in self.inputs['noise_rms']:
            field.setEnabled(bool(noise_unit))
        try:
            self.rules = limits_from_text({key: tuple(field.text().strip().replace(',', '.') for field in fields)
                                           for key, fields in self.inputs.items()
                                           if key in metric_keys and (key != 'noise_rms' or noise_unit)})
        except ValueError as error:
            rule_error = str(error)
        self.rule_error = rule_error
        self.counts, self.recorder_counts = Counter(), Counter()
        self.dead_reasons = {}
        self.metric_counts = {key: Counter() for key in metric_keys}
        combination_counts = new_combo_counts(self.rules if self.wired else {})
        combination_eligible = 0
        rows = []
        zero_offsets = self.signal_evidence[0] if self.signal_evidence else frozenset()
        per_metric = {key: {key: bounds} for key, bounds in self.rules.items()}
        if self.record is not None:
            seismic = seismic_channel_type(self.record)
            scope, display_filter = self.scope.currentData(), self.filter.currentData()
            for ordinal, trace in enumerate(self.record.traces, 1):
                if scope == 'seismic' and trace.channel_type != seismic:
                    continue
                recorded = recorder_status(trace)
                values = measurement_values(trace, source, ordinal, wired=self.wired)
                dead = (dead_channel_reason(trace, values if self.wired else {}, self.rules, zero_offsets)
                        if trace.channel_type == seismic else None)
                if dead:
                    status = 'dead'
                    self.dead_reasons[ordinal] = dead
                else:
                    status = classify(values, self.rules)
                    self.counts[status] += 1
                    if self.wired and trace.channel_type == seismic:
                        combination_eligible += 1
                        count_combinations(combination_counts, values, self.rules)
                    for key, counts in self.metric_counts.items():
                        if key in per_metric:
                            outcome = classify(values, per_metric[key])
                        else:
                            outcome = 'unconfigured' if key in values else 'unknown'
                        counts[outcome] += 1
                self.recorder_counts[recorded] += 1
                if display_filter in ('all', status) or (display_filter == 'recorder' and recorded in ('fail', 'warning')):
                    rows.append((ordinal, recorded, status))
        self.combination_counts = combo_summary(combination_counts, combination_eligible)
        self.model.reset(self.record, source, rows, metric_keys, self.wired, self.dead_reasons)
        self.import_button.setEnabled(self.record is not None and self.job is None)
        self.template_button.setEnabled(self.record is not None)
        self.clear_button.setEnabled(source is not None and self.job is None)
        self.ratio_button.setEnabled(self.record is not None)
        if self.record is None:
            self.context.setText('Atış listesinden bir kayıt seçin.')
        else:
            caption = f'FFID {self.record.ffid} · {Path(self.record.path).name} · Rev {self.record.revision}'
            origin = 'SEG-D başlığı · Sercel 0x61'
            if source:
                origin = (origin + ' · Noise CSV' if self.wired else 'CSV') + f' · {source.filename}'
            self.context.setText(f'{caption} · Ölçüm kaynağı {origin}')
        total = sum(self.counts.values())
        dead_total = len(self.dead_reasons)
        passed, failed = self.counts['pass'], self.counts['fail']
        recorder = self.recorder_counts
        classified = passed + failed
        rate = f'{passed}/{classified} (%{100*passed/classified:.1f})' if classified else '—'
        total_rate = f' (%{100*passed/total:.1f})' if total else ''
        limits = (f'Limit sonucu · Geçti {passed}/{total}{total_rate} · Limit dışı {failed} · Bilinmiyor {self.counts["unknown"]}'
                  f' · Geçme oranı (sonucu belirlenenler) {rate}') if self.rules else (rule_error or 'Limit sonucu · Alt veya üst sınır girin.')
        signal_note = ''
        if self.signal_error:
            signal_note = f' · Örnek doğrulama hatası {self.signal_error}'
        elif self.signal_job is not None:
            signal_note = ' · Ham izler doğrulanıyor'
        elif self.signal_evidence:
            _, checked, expected = self.signal_evidence
            if checked != expected:
                signal_note = f' · Ham iz doğrulaması kısmi ({checked}/{expected})'
        reason_counts = Counter(self.dead_reasons.values())
        channel_summary = (f'Kapsamdaki iz {total + dead_total} · Ölü kanal / İz yok {dead_total} · '
                           f'Oran paydası {total}{signal_note}')
        if dead_total:
            channel_summary += (f'\nÖrnek yok {reason_counts["no_samples"]} · Sıfır iz {reason_counts["zero_filled"]}'
                                f' · Dört ölçüm kuralı {reason_counts["four_metrics"]}')
        self.summary.setText(f'{channel_summary}\n{limits}\nCihaz testi · Geçti {recorder["pass"]} · Kaldı {recorder["fail"]} · '
                             f'Uyarı {recorder["warning"]} · Bilinmiyor {recorder["unknown"] + recorder["ambiguous"]} · '
                             f'Tabloda {len(rows)}/{total + dead_total} iz')
        for key, counts in self.metric_counts.items():
            measured, ok, bad, missing = self.metric_stats[key]
            measured.setText(f'{total-counts["unknown"]}/{total}' if total else '—')
            for label, outcome in ((ok, 'pass'), (bad, 'fail'), (missing, 'unknown')):
                count = counts[outcome]
                label.setText(f'{count} (%{100*count/total:.1f})'
                              if total and (outcome == 'unknown' or key in self.rules) else '—')
        self.header.setPlainText('Tabloda bir iz seçin. Başlık baytları ve bilinen alanlar burada gösterilir.')
        if selected is not None:
            row = next((i for i, (ordinal, _, _) in enumerate(rows) if ordinal == selected), None)
            if row is not None:
                self.table.selectRow(row)
        if self.ratio_window is not None and self.ratio_window.isVisible():
            self.update_ratios()
        if self.daily_window is not None:
            self.daily_window.inputs_changed()

    def show_header(self, index, _previous):
        if not index.isValid() or self.record is None:
            return
        ordinal, recorded, outcome = self.model.rows[index.row()]
        trace = self.record.traces[ordinal - 1]
        test = trace.sensor_test
        dt = f'{trace.dt*1000:.9g} ms'
        start = f'{trace.t0*1000:.9g} ms' if trace.timing_known else 'bilinmiyor'
        lines = [f'Kayıt içi sıra {ordinal} · Scan {trace.scan_type} · Set {trace.channel_set} · İz no {trace.number}',
                 f'Kanal türü 0x{trace.channel_type:02X} · {trace.nsamples} örnek · dt {dt} · t0 {start} · Edit kodu {trace.edit_code}',
                 f'Cihaz testi {RECORDER[recorded]} · Limit sonucu {STATUS[outcome]}']
        if ordinal in self.dead_reasons:
            lines.append('Ölü kanal gerekçesi · ' + DEAD_REASONS[self.dead_reasons[ordinal]])
        if test:
            stamp = test.timestamp_us if test.timestamp_us is not None else 'bilinmiyor'
            lines.append(f'0x41 @ {test.offset} · Sonuç kodu 0x{test.result_code:02X} · Seri {test.serial or "—"} · SEG-D test zamanı {stamp} µs')
        for measurement in trace.sensor_measurements:
            spec = METRICS[measurement.key]
            value = f'{measurement.value:.9g}' if measurement.value is not None else '—'
            lo = f'{measurement.minimum:.9g}' if measurement.minimum is not None else '—'
            hi = f'{measurement.maximum:.9g}' if measurement.maximum is not None else '—'
            lines.append(f'0x61 @ {measurement.offset} · {spec["label"]} {value} {spec["unit"]} · '
                         f'Kayıtlı sınırlar [{lo}, {hi}] · SEG-D zamanı {measurement.timestamp_us or "—"} µs')
        if self.measurements and ordinal in self.measurements.rows:
            stamp = self.measurements.test_times_utc.get(ordinal, 'bilinmiyor')
            lines.append(f'CSV test zamanı {stamp} · {self.measurements.reference}')
        try:
            raw = read_trace_header(self.record, ordinal)
        except (OSError, SegdError, ValueError) as error:
            self.header.setPlainText('\n'.join(lines + [str(error)]))
            return
        schema = READER_SCHEMA['trace_inspection']
        base, width = schema['demux_bytes'], schema['extension_bytes']
        lines.append(f'\n{trace.header_offset:010X}  Demux  {raw[:base].hex(" ").upper()}')
        for start in range(base, len(raw), width):
            block = raw[start:start+width]
            kind = f' · 0x{block[-1]:02X}' if self.record.revision.startswith('3.') else ''
            lines.append(f'{trace.header_offset+start:010X}  THE {(start-base)//width+1}{kind}  {block.hex(" ").upper()}')
        self.header.setPlainText('\n'.join(lines))

    def report(self):
        if self.timer.isActive():
            self.refresh()
        source = self.measurements
        signal = self.signal_evidence
        verified = signal is not None and not self.signal_error and signal[1] == signal[2]
        seismic = seismic_channel_type(self.record)
        active = ((self.record, trace, measurement_values(trace, source, ordinal, wired=self.wired))
                  for ordinal, trace in enumerate(self.record.traces, 1)
                  if trace.channel_type == seismic and ordinal not in self.dead_reasons)
        map_data = receiver_map_data(active if verified else (), complete=verified, rules=self.rules,
                                     metrics=tuple(self.metric_counts), combinations=self.wired)
        return dict(algorithm_version=SCHEMA['algorithm_version'], record_uid=self.record.uid,
                    scope=self.scope.currentData(), limits=self.rules, limit_counts=dict(self.counts),
                    recorder_counts=dict(self.recorder_counts),
                    eligible_traces=sum(self.counts.values()),
                    dead_channels=dict(Counter(self.dead_reasons.values())),
                    metric_counts={key: dict(counts) for key, counts in self.metric_counts.items()},
                    combinations=self.combination_counts, combination_profile_supported=self.wired,
                    combination_algorithm_version=COMBINATION_ALGORITHM_VERSION,
                    receiver_map=map_data,
                    trace_sample_check=dict(checked=signal[1], expected=signal[2]) if signal else None,
                    threshold_source=('segd_header_plus_noise_csv' if self.wired else 'mapped_csv')
                    if source else 'segd_sercel_0x61',
                    measurements=None if not source else dict(file=source.filename, sha256=source.sha256,
                        test_reference=source.reference, noise_unit=source.noise_unit,
                        noise_db_reference=source.noise_db_reference, rows=len(source.rows)))
