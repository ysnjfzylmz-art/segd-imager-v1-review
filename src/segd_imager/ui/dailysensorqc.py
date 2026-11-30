"""Daily QC for the records already added to the shot list."""
from datetime import datetime
from html import escape
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QTextDocument, QTextOption
from PySide6.QtWidgets import (QComboBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QProgressBar,
                              QPushButton, QVBoxLayout)

from segd_imager.io.segd.reader import Record
from segd_imager.qc.daily_sensor_qc import (DAILY_ALGORITHM_VERSION, DAILY_METRICS, combination_success,
                                           evaluate_daily, parse_percent, record_identity)
from segd_imager.qc.sensor_qc import METRICS, WIRED_METRICS, limits_from_text
from segd_imager.qc.sensor_qc_combinations import COMBINATION_ALGORITHM_VERSION, COMBINATION_LABELS
from segd_imager.ui.receiver_map import receiver_map_section, update_map_choices
from segd_imager.ui.sensor_report_window import SensorReportWindow
from segd_imager.ui.sensorqcratios import (CHART_URL, CHART_WIDTH, DEAD_CHANNEL_COLOR, METRIC_NAMES, OUTCOMES,
                                          choose_pdf_file, draw_ratio_chart, ratio, save_report_pdf)


STATE_LABELS = {'pass': 'Kabul edilebilir', 'fail': 'Limit dışı', 'unknown': 'Belirsiz',
                'unconfigured': 'Değerlendirilmedi'}
DAILY_COLORS = {status: color for status, _, color in OUTCOMES}
STALE_REPORT = ('Atış listesi, ölçüm kaynağı veya limit değişti. Ekranda önceki değerlendirme var. '
                'PDF için yeniden değerlendirin.')


def percentage(value):
    return f'%{value:f}'.replace('.', ',')


def display_success(rate):
    if rate is None:
        return 'Ölçüm yok'
    lower, upper = (f'%{float(value):.2f}'.replace('.', ',') for value in rate)
    return lower if rate[0] == rate[1] else f'{lower}–{upper}'


def state_label(state):
    return f'<b style="color:{DAILY_COLORS[state]}">{STATE_LABELS[state]}</b>'


def shot_identity(shot, *, show_ordinal=False):
    name = f'{shot["ffid"]} · {escape(shot["filename"])}'
    return f'{name} · Kayıt {shot["ordinal"]}' if show_ordinal or shot['ordinal'] > 1 else name


def coverage_ratio(count, total):
    return f'{count}/{total} ({ratio(count, total)})' if total else '—'


def inventory_details(report):
    removed = []
    for shot in report['removed_shots']:
        identity = shot_identity(shot, show_ordinal=True)
        removed.append(f'<li><b>{identity}</b> · Bayt {shot["offset"]}<br />{escape(shot["path"])}</li>')
    diagnoses = []
    for path, code, offset, message in report['diagnostics']:
        status = 'Tarama iptal edildi' if code == 'Cancelled' else f'Okunamadı · {escape(code)}'
        location = f' · Bayt {offset}' if offset is not None else ''
        diagnoses.append(f'<li><b>{escape(Path(path).name)}</b> · {status}{location}'
                         f'<br />{escape(path)}<br />{escape(message)}</li>')
    removed_text = '<ul>' + ''.join(removed) + '</ul>' if removed else '<p>Yok.</p>'
    diagnoses_text = '<ul>' + ''.join(diagnoses) + '</ul>' if diagnoses else '<p>Yok.</p>'
    return (f'<h2>Günlük QC dışında bırakılan atışlar</h2>{removed_text}'
            '<h2>Okunamayan kaynaklar ve tarama tanıları</h2>'
            '<p class="meta">Tanı satırı, adedi bilinen bir atışı temsil etmeyebilir.</p>'
            f'{diagnoses_text}')


def combination_tables(report):
    headings = {key: escape(label) for key, label in COMBINATION_LABELS.items()}
    summary_rows = []
    for key, label in headings.items():
        row = report['combinations'][key]
        if row['configured'] and row['eligible']:
            denominator = row['eligible']
            cells = tuple(f'{row[status]} ({ratio(row[status], denominator)})'
                          for status in ('pass', 'fail', 'common_fail', 'unknown'))
            cells += (str(denominator), display_success(row['pooled']), display_success(row['average']))
        elif row['configured']:
            cells = ('—', '—', '—', '—', '0', '—', '—')
        else:
            cells = ('—', '—', '—', '—', '—', 'Sınır eksik', '—')
        summary_rows.append(f'<tr><td>{label}</td>' + ''.join(f'<td>{item}</td>' for item in cells) + '</tr>')

    shot_rows = []
    for shot in report['shots']:
        cells = [shot_identity(shot)]
        for key in headings:
            row = shot['combinations'][key]
            if row['configured'] and row['eligible']:
                common = row['common_fail']
                value = (f'{row["pass"]}/{row["eligible"]} · {display_success(combination_success(row))}'
                         f'<br /><span class="meta">İhlal {row["fail"]} · Eksik {row["unknown"]}</span>'
                         f'<br />Ortak hata {common} ({ratio(common, row["eligible"])})')
            elif row['configured'] and shot['total'] and shot['eligible'] is None:
                value = 'Payda doğrulanmadı'
            else:
                value = '—'
            cells.append(value)
        shot_rows.append('<tr>' + ''.join(f'<td>{item}</td>' for item in cells) + '</tr>')

    shot_section = ''
    if shot_rows:
        shot_head = ''.join(f'<th>{label}</th>' for label in headings.values())
        shot_section = f'''<h2>Atış bazında kombinasyonlar</h2>
           <table width="100%" cellspacing="2" cellpadding="3">
             <thead><tr><th>FFID / Dosya</th>{shot_head}</tr></thead>{''.join(shot_rows)}</table>'''
    return f'''<h2>Ölçüm kombinasyonları ve ortak hatalar</h2>
       <p>Bir kanalın birlikte geçmesi için kombinasyondaki tüm ölçümlerin sınır içinde olması gerekir.
          İhlal, seçili ölçümlerden en az birinin limit dışı olduğunu gösterir. Ortak hata, aynı atışın aynı
          kanalında seçili ölçümlerin hepsi limit dışıysa sayılır. Ortak hata oranı doğrulanmış olayları kapsar.
          Üçlü hata ilgili üç ikili sayımda da yer alır. İkili sayımlar toplanırsa izler tekrar sayılabilir.</p>
       <p>Ham iz denetimi tamamlanan atışların uygun izleri ortak paydayı oluşturur. Aynı kanalın farklı
          atışlardaki gözlemleri tabloda ayrı sayılır. Atış ortalamasında her atış eşit ağırlıktadır.
          Eksik ölçümler olası başarı aralığını genişletir.</p>
       <table width="100%" cellspacing="2" cellpadding="3">
         <thead><tr><th>Kombinasyon</th><th>Geçen</th><th>İhlal</th><th>Ortak hata</th><th>Eksik</th>
         <th>Payda</th><th>Birleşik başarı</th><th>Atış ortalaması</th></tr></thead>
         {''.join(summary_rows)}</table>
       {shot_section}'''


def daily_document(report, parent=None, *, map_criterion=None, map_width=None):
    document = QTextDocument(parent)
    document.setDocumentMargin(12)
    document.setDefaultFont(QFont('Segoe UI', 10))
    options = QTextOption()
    options.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    document.setDefaultTextOption(options)
    if report is None:
        document.setPlainText('Ölçüm sınırlarını ve günlük asgari başarı yüzdelerini girin. '
                              'Değerlendir, listedeki atışların sağlıklı kanal yüzdelerini ortalar.')
        return document

    shots = report['shots']
    total = len(shots)
    rules = report['rules']
    targets = report['targets']
    summaries = []
    chart_rows = []
    for key, metric in report['metrics'].items():
        name = METRIC_NAMES[key]
        average = metric['average']
        target = targets.get(key)
        value = display_success(average) if key in rules else 'Ölçüm sınırı girilmedi'
        threshold = percentage(target) if target is not None else '—'
        coverage = coverage_ratio(metric['measured_traces'], report['eligible_traces'])
        cells = (name, value, threshold, coverage, f'{metric["measured_shots"]}/{total}',
                 state_label(metric['status']))
        summaries.append('<tr>' + ''.join(f'<td>{cell}</td>' for cell in cells) + '</tr>')

        lower, upper = (map(float, average) if average is not None else (0., 100.))
        segments = ((lower, DAILY_COLORS['pass']), (upper - lower, DAILY_COLORS['unknown']),
                    (100. - upper, DAILY_COLORS['fail']))
        chart_rows.append((name, segments, 100 if key in rules else 0))

    chart, height = draw_ratio_chart(chart_rows, targets={METRIC_NAMES[key]: float(value)
                                                          for key, value in targets.items()})
    document.addResource(QTextDocument.ResourceType.ImageResource, CHART_URL, chart)
    legend = ' &nbsp; '.join(f'<span style="color:{DAILY_COLORS[key]}">■</span> {label}' for key, label in (
        ('pass', 'Sağlıklı'), ('fail', 'Limit dışı'), ('unknown', 'Belirsiz')))
    if targets:
        legend += ' &nbsp; <span style="color:#13283a">┃</span> Kabul eşiği'

    thresholds = []
    for key in DAILY_METRICS:
        if key in rules:
            bounds = ' / '.join('—' if value is None else f'{value:.9g}'.replace('.', ',')
                                for value in rules[key])
            thresholds.append(f'{METRIC_NAMES[key]} [{METRICS[key]["unit"]}] {bounds}')
    criteria = ' &nbsp; · &nbsp; '.join(thresholds) or 'Ölçüm sınırı girilmedi.'

    worst = report['worst']
    worst_title = ('Günün en düşük başarı oranlı atışları' if len(worst) > 1
                   else 'Günün en düşük başarı oranlı atışı')
    if worst:
        worst_lines = []
        for shot in worst:
            values = ' · '.join(f'{METRIC_NAMES[key]} {display_success(shot["success"][key])}'
                                for key in DAILY_METRICS)
            worst_lines.append(f'<b>{shot_identity(shot)}</b> &nbsp; · &nbsp; {values}')
        worst_note = '<br />'.join(worst_lines)
        if report['comparable'] < total:
            worst_note += f'<br />Karşılaştırma üç ölçümü de tam olan {report["comparable"]}/{total} atışı kapsar.'
    else:
        worst_note = 'Üç ölçüm için de sağlıklı kanal yüzdesi kesin hesaplanabilen atış yok.'

    details = []
    for shot in shots:
        eligible, excluded = shot['eligible'], shot['excluded']
        identity = shot_identity(shot)
        if shot['note']:
            identity += '<br /><span class="meta">' + escape(shot['note']) + '</span>'
        cells = [identity, f'{eligible}/{shot["total"]}' if eligible is not None else f'—/{shot["total"]}',
                 f'<span style="color:{DEAD_CHANNEL_COLOR}">{excluded}</span>' if excluded else
                 '0' if excluded == 0 else '—']
        for key in DAILY_METRICS:
            rate = shot['success'][key]
            value = display_success(rate) if key in rules else '—'
            if rate is not None and rate[0] != rate[1]:
                value += f'<br /><span class="meta">Eksik {shot["metrics"][key]["unknown"]}</span>'
            cells.append(value)
        details.append('<tr>' + ''.join(f'<td>{value}</td>' for value in cells) + '</tr>')
    headings = ('FFID / Dosya', 'Payda / Toplam', 'Ölü / İz yok', *(METRIC_NAMES[key] for key in DAILY_METRICS))
    widths = (28, 12, 9, 17, 17, 17)
    table_head = ''.join(f'<th width="{width}%">{label}</th>'
                         for label, width in zip(headings, widths, strict=True))
    diagnostics = report['diagnostics']
    coverage_note = ('<p>Kapsam eksik. Günlük karar, okunamayan kaynak veya doğrulanamayan ham iz '
                     'nedeniyle kesinleştirilemedi. Aşağıdaki limit sonuçları hesaplanan kapsama aittir.</p>'
                     if report['coverage_incomplete'] else '')

    document.setHtml(f'''<html><head><style>
      body {{ color:#20384c; font-family:'Segoe UI'; font-size:12px; }}
      h1 {{ font-size:29px; color:#14374b; margin:3px 0 7px 0; }}
      h2 {{ font-size:16px; color:#14374b; margin:8px 0 3px 0; }}
      p {{ margin:4px 0; }} th {{ background-color:#e9eff4; }} td {{ background-color:#f6f8fa; }}
      .meta {{ color:#52667a; }}
    </style></head><body>
      <h1>Günlük Sensör QC</h1>
      <p><b>Günlük karar</b> {state_label(report["daily_status"])} ·
         <b>Hesaplanan kapsamın limit uygunluğu</b> {state_label(report["limit_status"])}</p>
      {coverage_note}
      <h2>Kayıt ve ölçüm kapsamı</h2>
      <p>{report['source_count']} kaynak dosyası · Hesaba alınan {total} atış ·
         Dışlanan {len(report['removed_shots'])} atış ·
         Tanılı {len({path for path, _, _, _ in diagnostics})} kaynak ({len(diagnostics)} tanı)</p>
      <p>Ham iz denetimi tamamlanan atış {report['checked_shots']}/{total} ·
         Doğrulanan/indekslenen sismik iz {coverage_ratio(report['verified_traces'], report['indexed_traces'])}<br />
         Oran paydasındaki/doğrulanan sismik iz {coverage_ratio(report['eligible_traces'], report['verified_traces'])} ·
         <span style="color:{DEAD_CHANNEL_COLOR}">Ölü kanal / iz yok
         {report['verified_traces'] - report['eligible_traces']} iz · {report['excluded_shots']} atışta</span></p>
      {receiver_map_section(document, report.get('receiver_map'), criterion=map_criterion, daily=True, map_width=map_width)}
      <h2>Limit uygunluğu ve ölçüm kapsamı</h2>
      <p><img src="{CHART_URL.toString()}" width="{CHART_WIDTH}" height="{height}" /></p>
      <p>{legend}</p>
      <table width="100%" cellspacing="2" cellpadding="3"><thead><tr><th>Parametre</th>
         <th>Ortalama</th><th>Asgari başarı</th><th>Ölçülen iz / Payda</th>
         <th>Tam ölçümlü atış</th><th>Karar</th></tr></thead>
         {''.join(summaries)}</table>
      <h2>{worst_title}</h2><p>{worst_note}</p>
      {inventory_details(report)}
      <h2>Atış bazında sağlıklı kanal oranları</h2>
      <p class="meta">Etkin ölçüm sınırları (alt / üst) · {criteria}</p>
      <table width="100%" cellspacing="2" cellpadding="3">
        <thead><tr>{table_head}</tr></thead>{''.join(details)}</table>
      {combination_tables(report)}
      <h2>Hesap yöntemi</h2>
      <p>Ölü kanal ve iz yok grubu oran paydasından ayrılır. Günlük ortalamada her atış eşit ağırlıktadır.
         Eksik ölçüm başarı aralığı verir. Alt uç eşiğe ulaşırsa sonuç kabul edilebilir, üst uç eşikten düşükse
         limit dışı, diğer durumda belirsizdir. En düşük atış, üç tam ölçüm yüzdesinin ortalamasıyla seçilir.</p>
      <p class="meta">{DAILY_ALGORITHM_VERSION} · {COMBINATION_ALGORITHM_VERSION} · Hesap zamanı {escape(report['captured_at'])}</p>
    </body></html>''')
    return document


class DailySensorQCWindow(SensorReportWindow):
    progress_updated = Signal(int, int, int)

    def __init__(self, panel):
        super().__init__(panel.owner, 'Günlük Sensör QC')
        self.panel = panel
        self.owner = panel.owner
        self.job = None
        self.snapshot_signature = None
        self._setup_message = ''
        self.resize(1050, 795)
        layout = QVBoxLayout(self)
        fields = QGridLayout()
        for column, heading in enumerate(('Ölçüm', 'Alt sınır', 'Üst sınır', 'Asgari günlük başarı (%)')):
            fields.addWidget(QLabel(heading), 0, column)
        self.measurement_limits = {}
        self.targets = {}
        for row, key in enumerate(DAILY_METRICS, 1):
            label = METRIC_NAMES[key]
            fields.addWidget(QLabel(f'{label} [{METRICS[key]["unit"]}]'), row, 0)
            lower = QLineEdit(placeholderText='Alt sınır', maxLength=24)
            upper = QLineEdit(placeholderText='Üst sınır', maxLength=24)
            target = QLineEdit(placeholderText='Boş = eşik yok', maxLength=16)
            for column, (field, name) in enumerate(
                    ((lower, 'alt ölçüm sınırı'), (upper, 'üst ölçüm sınırı'),
                     (target, 'günlük asgari başarı yüzdesi')), 1):
                field.setAccessibleName(f'{label} {name}')
                field.textChanged.connect(self.inputs_changed)
                fields.addWidget(field, row, column)
            self.measurement_limits[key] = lower, upper
            self.targets[key] = target
        layout.addLayout(fields)
        hint = QLabel('İki ölçüm sınırı da boşsa Sensör QC sınırları kullanılır. '
                      'Tek bir sınır girildiğinde ölçüm o yönde denetlenir.')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.map_criterion = QComboBox()
        self.map_criterion.setAccessibleName('Günlük alıcı haritası ölçütü')
        update_map_choices(self.map_criterion, None)
        self.map_criterion.currentIndexChanged.connect(self.map_selection_changed)
        map_label = QLabel('Harita ölçütü')
        map_label.setBuddy(self.map_criterion)
        map_options = QHBoxLayout()
        map_options.addWidget(map_label)
        map_options.addWidget(self.map_criterion)
        map_options.addStretch(1)
        layout.addLayout(map_options)
        self.body.setAccessibleName('Günlük atış oranları ve atış ayrıntıları')
        layout.addWidget(self.body, 1)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        self.feedback.setTextFormat(Qt.TextFormat.PlainText)
        self.run_button = QPushButton('Değerlendir')
        self.run_button.clicked.connect(self.start)
        self.cancel_button = QPushButton('İptal')
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        self.save_button = QPushButton('PDF kaydet…')
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_pdf)
        actions = QHBoxLayout()
        actions.addWidget(self.feedback, 1)
        for button in (self.run_button, self.cancel_button, self.save_button, self.fullscreen_button, self.close_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.progress_updated.connect(self.on_progress)
        self.render_report()

    def _make_report_document(self, map_width):
        return daily_document(self.report, self, map_criterion=self.map_criterion.currentData(), map_width=map_width)

    def map_selection_changed(self):
        if self.report is not None:
            self.render_report()
            self.body.scrollToAnchor('receiver-map')

    def inventory(self):
        records = []
        diagnostics = []
        for entry in self.owner.entries:
            if isinstance(entry, Record):
                records.append(entry)
            else:
                offset = None if entry['code'] == 'Cancelled' else entry['offset']
                diagnostics.append((entry['path'], entry['code'], offset, entry['message']))
        removed = tuple(record for path, inspection in self.owner.inspections.items()
                        for record in inspection.records
                        if record.uid in self.owner._removed_shots.get(path, ()))
        return tuple(records), removed, tuple(diagnostics)

    def noise_unit(self):
        source = self.panel.measurements if self.panel.wired else None
        return source.noise_unit if source else ''

    def measurement_texts(self):
        def values(fields):
            return tuple(field.text().strip().replace(',', '.') for field in fields)

        criteria = {}
        for key in WIRED_METRICS:
            if key == 'noise_rms' and not self.noise_unit():
                continue
            local = values(self.measurement_limits[key]) if key in self.measurement_limits else ()
            criteria[key] = local if any(local) else values(self.panel.inputs[key])
        return criteria

    def signature(self, inventory):
        records, removed, diagnostics = inventory
        criteria = tuple(self.measurement_texts().items())
        return (tuple((r.uid, r.fingerprint) for r in records), tuple(r.uid for r in removed), diagnostics,
                criteria, self.noise_unit(),
                tuple(sorted((uid, source.sha256) for uid, source in self.panel.wired_noise_sources.items())),
                tuple(field.text().strip() for field in self.targets.values()))

    def scanning(self):
        return bool(self.owner._scan_tokens or self.owner._pending_paths)

    def report_is_current(self):
        return (self.job is None and self.report is not None and not self.scanning()
                and self.snapshot_signature == self.signature(self.inventory()))

    def setup_message(self):
        if self.scanning():
            return 'Dosyalar taranıyor. Değerlendirme için taramanın tamamlanmasını bekleyin.'
        inventory = self.inventory()
        if not any(inventory):
            return 'Atış listesine SEG-D kayıtları ekleyin.'
        if not inventory[0]:
            return 'İndekslenmiş atış yok. Okunamayan ve dışlanan kaynaklar raporda gösterilebilir.'
        criteria = self.measurement_texts()
        if not any(any(criteria[key]) for key in DAILY_METRICS):
            return 'Sağlıklı kanal oranı için en az bir ölçümün alt veya üst sınırını girin.'
        if not any(field.text().strip() for field in self.targets.values()):
            return 'Günlük kabul kararı için asgari başarı yüzdesi girin.'
        return ''

    def inputs_changed(self):
        current = self.report_is_current()
        self.save_button.setEnabled(current)
        if self.job is not None:
            return
        previous = self._setup_message
        self._setup_message = self.setup_message()
        if self.report is not None and not current:
            self.feedback.setText(STALE_REPORT)
        elif self.report is None or self.feedback.text() in ('', previous, STALE_REPORT):
            self.feedback.setText(self._setup_message)

    def start(self):
        if self.job is not None:
            return
        inventory = self.inventory()
        records, removed, diagnostics = inventory
        if self.scanning() or not any(inventory):
            self.feedback.setText('Atış listesine kayıt ekleyin ve dosya taramasının bitmesini bekleyin.')
            return
        try:
            rules = limits_from_text(self.measurement_texts())
            targets = {key: parse_percent(field.text()) for key, field in self.targets.items() if field.text().strip()}
            missing = next((key for key in targets if key not in rules), None)
            if records and missing:
                raise ValueError(f'{METRIC_NAMES[missing]} için bu pencerede veya Sensör QC’de alt ya da üst sınır girin.')
        except ValueError as error:
            self.feedback.setText(str(error))
            return

        noise_unit = self.noise_unit()
        sources = {uid: source for uid, source in self.panel.wired_noise_sources.items()
                   if noise_unit and source.noise_unit == noise_unit}
        signal_checks = {}
        if self.panel.record is not None and self.panel.signal_evidence is not None:
            signal_checks[self.panel.record.uid] = self.panel.signal_evidence
        context = dict(rules=rules, targets=targets, diagnostics=diagnostics,
                       removed_shots=tuple(record_identity(record) for record in removed),
                       source_count=len(self.owner.inspections))
        signature = self.signature(inventory)
        self.owner._token += 1
        token, cancel = self.owner._token, Event()
        self.job = token, cancel, context, signature
        self.progress.setRange(0, max(1, len(records)))
        self.progress.setValue(0)
        self.progress.show()
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.save_button.setEnabled(False)
        self.feedback.setText(f'{len(records)} atış değerlendiriliyor…')
        self.owner._submit(token, lambda: evaluate_daily(
            records, rules, targets, sources, signal_checks, cancel,
            lambda done, total: self.progress_updated.emit(token, done, total),
            incomplete_inventory=bool(diagnostics)), self.ready, cancel, background=True)

    def on_progress(self, token, done, total):
        if self.job is not None and token == self.job[0] and not self.job[1].is_set():
            self.progress.setValue(done)
            self.feedback.setText(f'{done}/{total} atış değerlendirildi.')

    def cancel(self):
        if self.job is not None:
            self.job[1].set()
            self.cancel_button.setEnabled(False)
            self.feedback.setText('Değerlendirme iptal ediliyor…')

    def ready(self, payload):
        token, result, error = payload
        if self.owner._closing or self.job is None or token != self.job[0]:
            return
        _, cancel, context, signature = self.job
        self.job = None
        self.progress.hide()
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        if cancel.is_set():
            self.feedback.setText('Değerlendirme iptal edildi.')
        elif error:
            self.feedback.setText(f'Değerlendirme tamamlanamadı. {error}')
        else:
            self.report = dict(result, **context, captured_at=datetime.now().astimezone().isoformat(timespec='seconds'))
            self.snapshot_signature = signature
            update_map_choices(self.map_criterion, self.report.get('receiver_map'))
            self.render_report()
            self.feedback.clear()
            self.inputs_changed()
        self.save_button.setEnabled(self.report_is_current())

    def save_pdf(self):
        report = self.report
        if not self.report_is_current():
            self.inputs_changed()
            return
        criterion = self.map_criterion.currentData()
        name = f'Gunluk-Sensor-QC-{report["captured_at"][:10]}.pdf'
        path = choose_pdf_file(self, 'Günlük Sensör QC raporunu kaydet', name)
        if path is None:
            return
        if self.report is not report or not self.report_is_current():
            self.inputs_changed()
            return
        if path.suffix.casefold() != '.pdf':
            self.feedback.setText('PDF için .pdf uzantılı bir dosya adı girin.')
            return
        if str(path.resolve()).casefold() in {source.casefold() for source in self.owner.inspections}:
            self.feedback.setText('PDF hedefi ayrı bir dosya olmalı. Kaynak kayıt korundu.')
            return
        try:
            save_report_pdf(path, 'Günlük Sensör QC',
                            daily_document(report, map_criterion=criterion))
        except OSError as error:
            self.feedback.setText(f'PDF kaydedilemedi. {error}')
        else:
            self.feedback.setText(f'Kaydedildi · {path.name}')
