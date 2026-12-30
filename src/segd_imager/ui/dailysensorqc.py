"""Daily QC for the records already added to the shot list."""
from datetime import datetime
from html import escape
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QTextDocument, QTextOption
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QProgressBar,
                              QPushButton, QVBoxLayout)

from segd_imager.export.sensor_fault_points import fault_export_rows, write_fault_points
from segd_imager.io.segd.reader import Record
from segd_imager.qc.daily_sensor_qc import (DAILY_ALGORITHM_VERSION, DAILY_METRICS, evaluate_daily,
                                           parse_percent, record_identity)
from segd_imager.qc.sensor_qc import METRICS, WIRED_DEFAULT_LIMIT_TEXT, limits_from_text
from segd_imager.qc.sensor_qc_combinations import COMBINATION_ALGORITHM_VERSION, COMBINATION_LABELS
from segd_imager.ui.receiver_map import _ALL_SENSOR_FAULTS, _ALL_SENSOR_LABEL, receiver_map_section, update_map_choices
from segd_imager.ui.receiver_map_dialog import ReceiverMapDialog
from segd_imager.ui.sensor_report_window import SensorReportWindow
from segd_imager.ui.sensorqcratios import (CHART_URL, CHART_WIDTH, DEAD_CHANNEL_COLOR, METRIC_NAMES, OUTCOMES,
                                          choose_pdf_file, draw_ratio_chart, ratio, save_report_pdf)


STATE_LABELS = {'pass': 'Kabul edilebilir', 'fail': 'Limit dışı', 'unknown': 'Belirsiz',
                'unconfigured': 'Değerlendirilmedi'}
DAILY_COLORS = {status: color for status, _, color in OUTCOMES}
STALE_REPORT = ('Atış listesi, ölçüm kaynağı veya limit değişti. Ekranda önceki değerlendirme var. '
                'PDF ve TXT kaydetmek için yeniden değerlendirin.')
SHOT_METRICS = ('tilt_pct', 'resistance_ohm', 'leakage_mohm')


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


def noise_scope_note(units, source_count, total, bounds):
    if not units:
        return ''
    note = f'Noise RMS · CSV bağlı atış {source_count}/{total} · {", ".join(units)}. '
    if len(units) > 1:
        note += 'Farklı birimler nedeniyle sayısal Noise RMS sınırı uygulanmadı. '
    elif bounds:
        limits = ' / '.join('—' if value is None else f'{value:.9g}'.replace('.', ',') for value in bounds)
        return note + f'Alt / üst sınır {limits}.'
    return note + 'Dört ölçüm kuralında Noise RMS için yalnız tam sıfır değeri kullanıldı.'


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


def combination_summary(report):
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
         {''.join(summary_rows)}</table>'''


def shot_table(report, criterion):
    shots = report['shots']
    rules = report['rules']
    headings = ['FFID / Dosya', 'Payda / Toplam', 'Ölü / İz yok']
    if criterion is None:
        title = '<h2>Atış bazında sağlıklı kanal oranları</h2>'
        headings.extend(METRIC_NAMES[key] for key in SHOT_METRICS)
        thresholds = []
        for key in SHOT_METRICS:
            if key in rules:
                bounds = ' / '.join('—' if value is None else f'{value:.9g}'.replace('.', ',')
                                    for value in rules[key])
                thresholds.append(f'{METRIC_NAMES[key]} [{METRICS[key]["unit"]}] {bounds}')
        note = ' &nbsp; · &nbsp; '.join(thresholds) or 'Ölçüm sınırı girilmedi.'
        note = '<p class="meta">Etkin ölçüm sınırları (alt / üst) · ' + note + '</p>'
    else:
        criteria = (report.get('receiver_map') or {}).get('criteria', {})
        if criterion == _ALL_SENSOR_FAULTS:
            label = _ALL_SENSOR_LABEL
            configured = bool(rules)
            definition = 'En az bir sensör ölçümü limit dışı olan kanal atış içinde bir kez sayılır.'
        else:
            selection = criteria.get(criterion, {})
            label = selection.get('label', criterion)
            configured = selection.get('configured', False)
            definition = ('Aynı atışın aynı kanalında seçili ölçümlerin tamamı limit dışı olduğunda ortak hata sayılır.'
                          if criterion in COMBINATION_LABELS else
                          'Seçili sensör ölçümü limit dışı olan kanallar sayılır.')
        title = f'<h2>Atış bazında hatalı kanallar</h2><p><b>{escape(label)}</b></p>'
        if not configured:
            return title + '<p>Bu seçim için gerekli ölçüm sınırlarını girip yeniden değerlendirin.</p>'
        matches = tuple(shot for shot in shots if shot['fault_counts'].get(criterion, 0))
        if not matches:
            return title + '<p>Değerlendirilen atışlarda bu seçim için doğrulanmış hata bulunmadı.</p>'
        note = (f'<p class="meta">{len(matches)}/{len(shots)} atışta doğrulanmış hata · {definition} '
                'Oranın paydası, ölü kanal ve iz yok grubu çıkarıldıktan sonra kalan tüm sismik izlerdir.</p>')
        shots = matches
        headings.append('Ortak hata / Payda' if criterion in COMBINATION_LABELS else 'Limit dışı / Payda')

    rows = []
    for shot in shots:
        eligible, excluded = shot['eligible'], shot['excluded']
        identity = shot_identity(shot, show_ordinal=True)
        if shot['note']:
            identity += '<br /><span class="meta">' + escape(shot['note']) + '</span>'
        cells = [identity, f'{eligible if eligible is not None else "—"}/{shot["total"]}',
                 f'<span style="color:{DEAD_CHANNEL_COLOR}">{excluded}</span>' if excluded else
                 '0' if excluded == 0 else '—']
        if criterion is None:
            for key in SHOT_METRICS:
                rate = shot['success'][key]
                value = display_success(rate) if key in rules else '—'
                if rate is not None and rate[0] != rate[1]:
                    value += f'<br /><span class="meta">Eksik {shot["metrics"][key]["unknown"]}</span>'
                cells.append(value)
        else:
            cells.append(coverage_ratio(shot['fault_counts'][criterion], eligible))
        rows.append('<tr>' + ''.join(f'<td>{value}</td>' for value in cells) + '</tr>')

    table_head = ''.join(f'<th>{label}</th>' for label in headings)
    return f'''{title}{note}
      <table width="100%" cellspacing="2" cellpadding="3">
        <thead><tr>{table_head}</tr></thead>{''.join(rows)}</table>'''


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
      {escape(report.get('noise_scope_note', ''))}
      {receiver_map_section(document, report.get('receiver_map'), criterion=map_criterion, daily=True, map_width=map_width)}
      {shot_table(report, map_criterion)}
      <h2>Limit uygunluğu ve ölçüm kapsamı</h2>
      <p><img src="{CHART_URL.toString()}" width="{CHART_WIDTH}" height="{height}" /></p>
      <p>{legend}</p>
      <table width="100%" cellspacing="2" cellpadding="3"><thead><tr><th>Parametre</th>
         <th>Ortalama</th><th>Asgari başarı</th><th>Ölçülen iz / Payda</th>
         <th>Tam ölçümlü atış</th><th>Karar</th></tr></thead>
         {''.join(summaries)}</table>
      <h2>{worst_title}</h2><p>{worst_note}</p>
      {inventory_details(report)}
      {combination_summary(report)}
      <h2>Hesap yöntemi</h2>
      <p>Ölü kanal ve iz yok grubu oran paydasından ayrılır. Günlük ortalamada her atış eşit ağırlıktadır.
         Eksik ölçüm başarı aralığı verir. Alt uç eşiğe ulaşırsa sonuç kabul edilebilir, üst uç eşikten düşükse
         limit dışı, diğer durumda belirsizdir. En düşük atış, üç tam ölçüm yüzdesinin ortalamasıyla seçilir.</p>
      <p class="meta">{DAILY_ALGORITHM_VERSION} · {COMBINATION_ALGORITHM_VERSION} · Hesap zamanı {escape(report['captured_at'])}</p>
    </body></html>''')
    return document


def choose_fault_txt_file(parent, title, suggestion):
    dialog = QFileDialog(parent, title)
    dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
    dialog.setNameFilter('Metin dosyası (*.txt)')
    dialog.setDefaultSuffix('txt')
    dialog.selectFile(suggestion)
    return Path(dialog.selectedFiles()[0]) if dialog.exec() else None


class DailySensorQCWindow(SensorReportWindow):
    fullscreen_on_caption_double_click = True
    progress_updated = Signal(int, int, int)

    def __init__(self, panel):
        super().__init__(panel.owner, 'Günlük Sensör QC')
        self.panel = panel
        self.owner = panel.owner
        self.job = None
        self.snapshot_signature = None
        self._setup_message = ''
        self.map_dialog = None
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
            default_lower, default_upper = WIRED_DEFAULT_LIMIT_TEXT[key]
            lower = QLineEdit(default_lower, placeholderText='Alt sınır', maxLength=24)
            upper = QLineEdit(default_upper, placeholderText='Üst sınır', maxLength=24)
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
        self.map_criterion.setAccessibleName('Günlük alıcı haritası ve atış listesi ölçütü')
        self.map_criterion.setToolTip('Haritadaki hata seçimi atış listesini de filtreler.')
        update_map_choices(self.map_criterion, None)
        self.map_criterion.currentIndexChanged.connect(self.map_selection_changed)
        map_label = QLabel('Harita ölçütü')
        map_label.setBuddy(self.map_criterion)
        self.map_inspect_button = QPushButton('Haritayı incele…')
        self.map_inspect_button.setToolTip('Alıcı haritasını filtrelemek, yakınlaştırmak ve kaydırmak için açar.')
        self.map_inspect_button.setEnabled(False)
        self.map_inspect_button.clicked.connect(self.open_map_inspector)
        map_options = QHBoxLayout()
        map_options.addWidget(map_label)
        map_options.addWidget(self.map_criterion)
        map_options.addWidget(self.map_inspect_button)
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
        self.save_txt_button = QPushButton('Hataları TXT kaydet…')
        self.save_txt_button.setEnabled(False)
        self.save_txt_button.setToolTip('Haritada tek bir sensör hatası veya ortak hata seçin. '
                                        'TXT, sonraki atışlarda düzeldiği doğrulanmamış noktaları bir kez kaydeder.')
        self.save_txt_button.clicked.connect(self.save_fault_txt)
        actions = QHBoxLayout()
        actions.addWidget(self.feedback, 1)
        for button in (self.run_button, self.cancel_button, self.save_button, self.save_txt_button,
                       self.fullscreen_button, self.close_button):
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
            self._update_map_inspector()

    def _update_map_inspector(self):
        data = self.report.get('receiver_map') if self.report is not None else None
        self.map_inspect_button.setEnabled(bool(data and data['layers']))
        if self.map_dialog is not None:
            self.map_dialog.set_map(data, self.map_criterion.currentData())

    def _select_inspector_criterion(self, criterion):
        index = self.map_criterion.findData(criterion)
        if index >= 0:
            self.map_criterion.setCurrentIndex(index)

    def open_map_inspector(self):
        if not self.map_inspect_button.isEnabled():
            return
        if self.map_dialog is None:
            self.map_dialog = ReceiverMapDialog(self)
            self.map_dialog.criterion_changed.connect(self._select_inspector_criterion)
        self._update_map_inspector()
        self.map_dialog.show()
        self.map_dialog.raise_()
        self.map_dialog.activateWindow()

    def closeEvent(self, event):
        if self.map_dialog is not None:
            self.map_dialog.close()
        super().closeEvent(event)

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

    def _daily_inputs(self, records):
        def values(fields):
            return tuple(field.text().strip().replace(',', '.') for field in fields)

        criteria = {}
        for key, fields in self.measurement_limits.items():
            local = values(fields)
            criteria[key] = local if any(local) else values(self.panel.inputs[key])
        # A missing CSV on the currently selected FFID must not hide verified
        # noise evidence for other shots. Never compare different RMS units.
        sources = {record.uid: source for record in records
                   if (source := self.panel.wired_noise_sources.get(record.uid)) and source.noise_unit}
        units = sorted({source.noise_unit for source in sources.values()})
        if len(units) == 1:
            bound = self.panel.wired_noise_limits.get(units[0])
            if bound and bound[0] in sources:
                criteria['noise_rms'] = tuple(text.replace(',', '.') for text in bound[1])
        return criteria, sources, units

    def signature(self, inventory):
        records, removed, diagnostics = inventory
        criteria, sources, _ = self._daily_inputs(records)
        return (tuple((r.uid, r.fingerprint) for r in records), tuple(r.uid for r in removed), diagnostics,
                tuple(criteria.items()), tuple((uid, source.sha256, source.noise_unit) for uid, source in sources.items()),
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
        criteria, sources, units = self._daily_inputs(inventory[0])
        if len(units) > 1:
            return noise_scope_note(units, len(sources), len(inventory[0]), None)
        if not any(any(criteria[key]) for key in DAILY_METRICS):
            return 'Sağlıklı kanal oranı için en az bir ölçümün alt veya üst sınırını girin.'
        if not any(field.text().strip() for field in self.targets.values()):
            return 'Günlük kabul kararı için asgari başarı yüzdesi girin.'
        return ''

    def inputs_changed(self):
        current = self.report_is_current()
        self.save_button.setEnabled(current)
        self.save_txt_button.setEnabled(current)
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
            criteria, sources, units = self._daily_inputs(records)
            rules = limits_from_text(criteria)
            targets = {key: parse_percent(field.text()) for key, field in self.targets.items() if field.text().strip()}
            missing = next((key for key in targets if key not in rules), None)
            if records and missing:
                raise ValueError(f'{METRIC_NAMES[missing]} için bu pencerede veya Sensör QC’de alt ya da üst sınır girin.')
        except ValueError as error:
            self.feedback.setText(str(error))
            return

        signal_checks = {}
        if self.panel.record is not None and self.panel.signal_evidence is not None:
            signal_checks[self.panel.record.uid] = self.panel.signal_evidence
        context = dict(rules=rules, targets=targets, diagnostics=diagnostics,
                       noise_scope_note=noise_scope_note(units, len(sources), len(records), rules.get('noise_rms')),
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
        self.save_txt_button.setEnabled(False)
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
            self._update_map_inspector()
            self.feedback.clear()
            self.inputs_changed()
        current = self.report_is_current()
        self.save_button.setEnabled(current)
        self.save_txt_button.setEnabled(current)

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
        if criterion != self.map_criterion.currentData():
            self.feedback.setText('Harita ölçütü değişti. PDF kaydetmeyi yeniden başlatın.')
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

    def save_fault_txt(self):
        report = self.report
        if not self.report_is_current():
            self.inputs_changed()
            return
        criterion = self.map_criterion.currentData()
        fault_name = METRIC_NAMES.get(criterion) or COMBINATION_LABELS.get(criterion)
        if fault_name is None:
            self.feedback.setText('TXT için haritadan tek bir sensör hatası veya ortak hata seçin.')
            return
        rows = fault_export_rows(report, criterion)
        historical_rows = fault_export_rows(report, criterion, include_recovered=True)
        count = sum(shot['fault_counts'].get(criterion, 0) for shot in report['shots'])
        historical_locations = {(row['crs_signature'], row['easting_m'], row['northing_m']) for row in historical_rows}
        unresolved_locations = {(row['crs_signature'], row['easting_m'], row['northing_m']) for row in rows}
        recovered = len(historical_locations - unresolved_locations)
        recovery_note = f'{recovered} hatalı alıcı noktası daha sonraki atışlarda limit içine döndü.' if recovered else ''
        missing = count - len(historical_rows)
        if not rows:
            notes = ['Bu seçim için dışa aktarılabilecek açık hata noktası bulunmadı.']
            if recovery_note:
                notes.append(recovery_note)
            if missing:
                notes.append(f'Kullanılabilir koordinatı olmayan {missing} gözlem var.')
            self.feedback.setText(' '.join(notes))
            return
        name = f'Gunluk-Sensor-QC-Hatalar-{report["captured_at"][:10]}.txt'
        path = choose_fault_txt_file(self, 'Günlük Sensör QC hatalarını kaydet', name)
        if path is None:
            return
        if self.report is not report or not self.report_is_current():
            self.inputs_changed()
            return
        if criterion != self.map_criterion.currentData():
            self.feedback.setText('Harita ölçütü değişti. TXT kaydetmeyi yeniden başlatın.')
            return
        if path.suffix.casefold() != '.txt':
            self.feedback.setText('TXT için .txt uzantılı bir dosya adı girin.')
            return
        try:
            resolved = str(path.resolve()).casefold()
            measurements = (*self.panel.wired_noise_sources.values(), self.panel.measurements)
            sources = (*self.owner.inspections, *(row[0] for row in report['diagnostics']),
                       *(item.source_path for item in measurements if item is not None and item.source_path is not None))
            if any(resolved == str(Path(source).resolve()).casefold() for source in sources):
                self.feedback.setText('TXT hedefi ayrı bir dosya olmalı. Kaynak kayıt korundu.')
                return
            saved = write_fault_points(path, rows, fault_name)
        except (OSError, ValueError) as error:
            self.feedback.setText(f'TXT kaydedilemedi. {error}')
        else:
            notes = [f'{saved} benzersiz hatalı alıcı noktası kaydedildi · {path.name}']
            if len(rows) > saved:
                notes.append(f'{len(rows) - saved} tekrarlı gözlem aynı koordinatta birleştirildi.')
            if recovery_note:
                notes.append(recovery_note)
            if missing:
                notes.append(f'Kullanılabilir koordinatı olmayan {missing} gözlem aktarılmadı.')
            if report['coverage_incomplete']:
                notes.append('Aktarım, raporun doğrulanmış kapsamıyla sınırlı.')
            self.feedback.setText(' '.join(notes))
