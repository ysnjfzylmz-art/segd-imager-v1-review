"""A read-only shot QC summary with the same counts on screen and in PDF."""
from datetime import datetime
from html import escape
from pathlib import Path

from PySide6.QtCore import QIODevice, QMarginsF, QPointF, QRectF, QSaveFile, QSizeF, Qt, QUrl
from PySide6.QtGui import (QColor, QFont, QImage, QPageLayout, QPageSize, QPainter,
                           QPdfWriter, QTextDocument, QTextOption)
from PySide6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from segd_imager.qc.sensor_qc import METRICS
from segd_imager.qc.sensor_qc_combinations import COMBINATION_LABELS, COMBINATIONS
from segd_imager.ui.receiver_map import receiver_map_section, update_map_choices
from segd_imager.ui.sensor_report_window import SensorReportWindow


DEAD_CHANNEL_COLOR = '#5b35a3'
LIMIT_OUTSIDE_COLOR = '#a6394b'

OUTCOMES = (
    ('pass', 'Geçti', '#26735e'),
    ('fail', 'Limit dışı', LIMIT_OUTSIDE_COLOR),
    ('unknown', 'Bilinmiyor', '#6b7685'),
    ('unconfigured', 'Limitsiz', '#49729c'),
)
METRIC_NAMES = {'noise_rms': 'Noise', 'leakage_mohm': 'Leakage', 'tilt_pct': 'Tilt',
                'resistance_ohm': 'Resistance', 'tilt_deg': 'Tilt dijital', 'leakage_ua': 'Leakage akım'}
REASON_NAMES = {'no_samples': 'Örnek yok', 'zero_filled': 'Sıfır iz', 'four_metrics': 'Dört ölçüm kuralı'}
SOURCE_NAMES = {'segd_sercel_0x61': 'SEG-D iz başlığı', 'segd_header_plus_noise_csv': 'SEG-D iz başlığı ve Noise CSV',
                'mapped_csv': 'Sensör test CSV'}
CHART_WIDTH = 600
CHART_URL = QUrl('qc:/ratios/chart')


def ratio(count, total):
    return f'%{100 * count / total:.2f}'.replace('.', ',') if total else '-'


def ratio_chart(report):
    """Scale each bar to its declared denominator, leaving zero-width segments invisible."""
    metrics = report['metric_counts']
    eligible = report['eligible_traces']
    excluded = sum(report['dead_channels'].values())
    rows = [('İz kapsamı', ((eligible, '#26735e'), (excluded, DEAD_CHANNEL_COLOR)), eligible + excluded)]
    rows.extend((METRIC_NAMES[key], tuple((counts.get(status, 0), color) for status, _, color in OUTCOMES),
                 eligible) for key, counts in metrics.items())
    return draw_ratio_chart(rows)


def draw_ratio_chart(rows, *, targets=None):
    height = 28 + 32 * len(rows)
    image = QImage(CHART_WIDTH * 2, height * 2, QImage.Format.Format_RGB32)
    image.fill(QColor('white'))
    painter = QPainter(image)
    try:
        painter.scale(2, 2)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        font = QFont('Segoe UI')
        font.setPixelSize(12)
        painter.setFont(font)
        left, width = 119, CHART_WIDTH - 138
        for percent in (0, 25, 50, 75, 100):
            x = left + width * percent / 100
            painter.setPen(QColor('#dce4eb'))
            painter.drawLine(QPointF(x, 22), QPointF(x, height - 3))
            painter.setPen(QColor('#455b70'))
            painter.drawText(QRectF(x - 19, 0, 38, 19), Qt.AlignmentFlag.AlignCenter, f'%{percent}')
        for index, (name, segments, total) in enumerate(rows):
            top = 26 + index * 32
            painter.setPen(QColor('#1d354a'))
            painter.drawText(QRectF(0, top, left - 8, 20), Qt.AlignmentFlag.AlignVCenter, name)
            painter.fillRect(QRectF(left, top, width, 20), QColor('#eff3f6'))
            if not total:
                continue
            start = 0
            for count, color in segments:
                end = start + count
                if count:
                    bar = QRectF(left + width * start / total, top, width * count / total, 20)
                    painter.fillRect(bar, QColor(color))
                    if bar.width() >= 58:
                        painter.setPen(QColor('white'))
                        painter.drawText(bar, Qt.AlignmentFlag.AlignCenter, ratio(count, total))
                start = end
            if targets is not None and name in targets:
                x = left + width * targets[name] / 100
                painter.fillRect(QRectF(x - 1, top - 3, 2, 26), QColor('#13283a'))
    finally:
        painter.end()
    return image, height


def _combination_table(report):
    results = report['combinations']
    title = '<h2>Ölçüm kombinasyonları ve ortak hatalar</h2>'
    if not report['combination_profile_supported']:
        return title + '<p>Bu atış için kablolu Tilt (%), Leakage ve Resistance profili doğrulanamadı.</p>'
    rows = []
    for key, metrics in COMBINATIONS.items():
        label = escape(COMBINATION_LABELS[key])
        result = results[key]
        eligible = result['eligible']
        if result['configured']:
            columns = [label, str(eligible)]
            for status in ('pass', 'fail', 'common_fail', 'unknown'):
                count = result[status]
                columns.append(f'{count} ({ratio(count, eligible)})' if eligible else f'{count} (—)')
        else:
            missing = ', '.join(METRIC_NAMES[metric] for metric in metrics if metric not in report['limits'])
            columns = [label, str(eligible), '—', '—', '—', '—']
            columns[0] += f'<br /><span class="meta">Ölçüm sınırı gerekli · {escape(missing)}</span>'
        rows.append('<tr>' + ''.join(f'<td>{value}</td>' for value in columns) + '</tr>')
    return (title + '<table width="100%" cellspacing="2" cellpadding="5">'
            '<tr><th>Kombinasyon</th><th>Oran paydası</th><th>Birlikte geçti</th>'
            '<th>En az bir ihlal</th><th>Ortak hata</th><th>Ölçüm eksik</th></tr>' + ''.join(rows) + '</table>'
            '<p class="meta">Bir iz, kombinasyondaki bütün sınırları karşıladığında geçer. '
            'Ortak hata, aynı alıcı izinde kombinasyondaki tüm ölçümlerin kendi sınırları dışında olmasıdır. '
            'Üçlü hata ilgili üç ikili sayımda da yer alır. İkili sayımlar toplanırsa izler tekrar sayılabilir. '
            'Eksik ölçümler paydada kalır. '
            'Ölü kanallar ve örneği olmayan izler paydadan ayrılır.</p>')


def report_document(report, parent=None, *, map_criterion=None, map_width=None):
    document = QTextDocument(parent)
    document.setDocumentMargin(12)
    document.setDefaultFont(QFont('Segoe UI', 10))
    options = QTextOption()
    options.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    document.setDefaultTextOption(options)
    if report is None:
        document.setPlainText('QC oranlarını görmek için bir atış seçin.')
        return document

    eligible = report['eligible_traces']
    reasons = report['dead_channels']
    excluded = sum(reasons.values())
    total = eligible + excluded
    source = SOURCE_NAMES[report['threshold_source']]
    external = report['measurements']
    if external:
        source += f' ({external["file"]})'
    scope = 'Sismik izler' if report['scope'] == 'seismic' else 'Tüm izler'
    chart, height = ratio_chart(report)
    document.addResource(QTextDocument.ResourceType.ImageResource, CHART_URL, chart)
    legend = ' &nbsp; '.join(f'<span style="color:{color}">■</span> {label}' for _, label, color in OUTCOMES)
    headings = '<th>Ölçüm</th><th>Alt / üst sınır</th>' + ''.join(f'<th>{label}</th>' for _, label, _ in OUTCOMES)
    table = []
    for key, counts in report['metric_counts'].items():
        unit = external['noise_unit'] if key == 'noise_rms' and external else METRICS[key]['unit']
        unit = '' if key == 'noise_rms' and unit == METRICS[key]['unit'] else unit or ''
        name = f'{METRIC_NAMES[key]} [{unit}]' if unit else METRIC_NAMES[key]
        bounds = report['limits'].get(key)
        limit = '-' if bounds is None else ' / '.join('-' if value is None else f'{value:.9g}'.replace('.', ',')
                                                      for value in bounds)
        cells = [escape(name), limit]
        for status, _, _ in OUTCOMES:
            count = counts.get(status, 0)
            cells.append(f'{count} ({ratio(count, eligible)})' if eligible else '-')
        table.append('<tr>' + ''.join(f'<td>{value}</td>' for value in cells) + '</tr>')

    check = report['trace_sample_check']
    if report['sample_error']:
        verification = 'Geçici sonuç. Ham iz doğrulaması sırasında hata oluştu.'
    elif check is None:
        verification = 'Geçici sonuç. Ham iz doğrulaması henüz tamamlanmadı.'
    elif check['checked'] != check['expected']:
        verification = f'Geçici sonuç. {check["checked"]}/{check["expected"]} tam ham iz doğrulandı.'
    else:
        verification = f'Tam ham iz doğrulaması {check["checked"]}/{check["expected"]}.'
    if report['rule_error']:
        verification += ' Limit girişi geçersiz. ' + report['rule_error']
    reason_text = ' · '.join(f'{label} {reasons.get(key, 0)}' for key, label in REASON_NAMES.items())
    recorder = report['recorder_counts']
    recorder_text = (f'Cihaz testi (tüm kapsam) · Geçti {recorder.get("pass", 0)} · Kaldı {recorder.get("fail", 0)}'
                     f' · Uyarı {recorder.get("warning", 0)}'
                     f' · Bilinmiyor {recorder.get("unknown", 0) + recorder.get("ambiguous", 0)}')
    document.setHtml(f'''<html><head><style>
        body {{ color:#20384c; font-family:'Segoe UI'; font-size:13px; }}
        h1 {{ font-size:30px; color:#14374b; margin-top:2px; margin-bottom:7px; }}
        h2 {{ font-size:17px; color:#14374b; margin-top:13px; margin-bottom:5px; }}
        p {{ margin-top:5px; margin-bottom:6px; }}
        th {{ background-color:#e9eff4; color:#20384c; }}
        td {{ background-color:#f6f8fa; }}
        .meta {{ color:#52667a; }}
    </style></head><body>
        <p style="color:#26735e; font-weight:bold">SEG-D IMAGER · SAHA KALİTE KONTROLÜ</p>
        <h1>Sensör QC oranları</h1>
        <p><b>FFID {report['ffid']}</b> · {escape(report['filename'])} · Rev {escape(report['revision'])} / {escape(report['codec'])}</p>
        <p class="meta">{scope} · Ölçüm kaynağı {escape(source)}</p>
        <h2>İz kapsamı ve ölçüm dağılımı</h2>
        <p><b>{total}</b> toplam iz &nbsp;&nbsp; <span style="color:{DEAD_CHANNEL_COLOR}">■</span>
           <b>{excluded}</b> ölü kanal / iz yok ({ratio(excluded, total)}) &nbsp;&nbsp;
           <span style="color:#26735e">■</span> <b>{eligible}</b> oran paydası</p>
        <p class="meta">{reason_text}</p>
        <p><img src="{CHART_URL.toString()}" width="{CHART_WIDTH}" height="{height}" /></p>
        <p>{legend}</p>
        <h2>Sayımlar ve uygulanan limitler</h2>
        <table width="100%" cellspacing="2" cellpadding="5"><tr>{headings}</tr>{''.join(table)}</table>
        <p>{recorder_text}</p>
        {_combination_table(report)}
        {receiver_map_section(document, report['receiver_map'], criterion=map_criterion, map_width=map_width)}
        <h2>Oranların hesabı</h2>
        <p>İz kapsamı çubuğu toplam iz sayısını kullanır. Ölçüm yüzdeleri, ölü kanal ve iz yok grubu
           ayrıldıktan sonra kalan izler üzerinden hesaplanır. Eksik ölçümler Bilinmiyor olarak paydada kalır.
           Limitsiz, ölçümün mevcut olduğu ve etkin sınır girilmediği durumdur.</p>
        <p class="meta">{escape(verification)}</p>
        <p class="meta">Kayıt UID {escape(report['record_uid'])} · {escape(report['algorithm_version'])}<br />
           Kombinasyon hesabı {escape(report['combination_algorithm_version'])}<br />
           Hesap zamanı {escape(report['captured_at'])}</p>
    </body></html>''')
    return document


def save_ratio_pdf(path, report, *, map_criterion=None):
    document = report_document(report, map_criterion=map_criterion)
    save_report_pdf(path, f'Sensör QC oranları - FFID {report["ffid"]}', document)


def save_report_pdf(path, title, document):
    """Write through a temporary file so a failed export leaves the destination intact."""
    target = QSaveFile(str(path))
    if not target.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(target.errorString())
    writer = QPdfWriter(target)
    writer.setTitle(title)
    writer.setCreator('SEG-D Imager')
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(13, 13, 13, 13), QPageLayout.Unit.Millimeter)
    writer.setResolution(96)
    width, height = writer.width(), writer.height()
    document.setPageSize(QSizeF(width, height))
    painter = QPainter()
    try:
        if not painter.begin(writer):
            raise OSError('PDF çizim aygıtı açılamadı.')
        for page in range(document.pageCount()):
            if page and not writer.newPage():
                raise OSError('PDF sayfası oluşturulamadı.')
            top = height * page
            painter.save()
            try:
                painter.translate(0, -top)
                document.drawContents(painter, QRectF(0, top, width, height))
            finally:
                painter.restore()
    finally:
        if painter.isActive():
            painter.end()
        del writer
    if not target.commit():
        raise OSError(target.errorString())


def choose_pdf_file(parent, title, suggestion):
    dialog = QFileDialog(parent, title)
    dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
    dialog.setNameFilter('PDF (*.pdf)')
    dialog.setDefaultSuffix('pdf')
    dialog.selectFile(suggestion)
    return Path(dialog.selectedFiles()[0]) if dialog.exec() else None


class SensorRatioWindow(SensorReportWindow):
    def __init__(self, owner):
        super().__init__(owner, 'Atış Sensör QC')
        self.resize(975, 754)
        self.map_criterion = QComboBox()
        self.map_criterion.setAccessibleName('Harita renklendirme ölçütü')
        self.map_criterion.currentIndexChanged.connect(self._map_criterion_changed)
        map_controls = QHBoxLayout()
        label = QLabel('Harita ölçütü')
        label.setBuddy(self.map_criterion)
        map_controls.addWidget(label)
        map_controls.addWidget(self.map_criterion)
        map_controls.addStretch()
        self.body.setAccessibleName('Sensör QC oranları ve hesap açıklaması')
        self.body.setStyleSheet('QTextBrowser { background: white; border: 1px solid #dce5ee; }')
        self.save_button = QPushButton('PDF kaydet…')
        self.save_button.clicked.connect(self.save_pdf)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        self.feedback.setTextFormat(Qt.TextFormat.PlainText)
        actions = QHBoxLayout()
        actions.addWidget(self.feedback, 1)
        actions.addWidget(self.save_button)
        actions.addWidget(self.fullscreen_button)
        actions.addWidget(self.close_button)
        layout = QVBoxLayout(self)
        layout.addLayout(map_controls)
        layout.addWidget(self.body, 1)
        layout.addLayout(actions)
        self.set_report(None)

    def set_report(self, report):
        if report is not None and self.report is not None:
            previous = {key: value for key, value in self.report.items() if key != 'captured_at'}
            if previous == report:
                return
        self.report = dict(report, captured_at=datetime.now().astimezone().isoformat(timespec='seconds')) if report else None
        update_map_choices(self.map_criterion, self.report['receiver_map'] if self.report else None)
        self.render_report()
        self.save_button.setEnabled(self.report is not None)
        self.feedback.clear()

    def _make_report_document(self, map_width):
        return report_document(self.report, self, map_criterion=self.map_criterion.currentData(), map_width=map_width)

    def _map_criterion_changed(self):
        self.render_report()
        self.body.scrollToAnchor('receiver-map')

    def save_pdf(self):
        report = self.report
        if report is None:
            return
        criterion = self.map_criterion.currentData()
        suggestion = f'FFID-{report["ffid"]}-Sensor-QC.pdf'
        path = choose_pdf_file(self, 'Sensör QC raporunu kaydet', suggestion)
        if path is None:
            return
        if path.suffix.casefold() != '.pdf':
            self.feedback.setText('PDF için .pdf uzantılı bir dosya adı girin.')
            return
        try:
            save_ratio_pdf(path, report, map_criterion=criterion)
        except OSError as error:
            self.feedback.setText(f'PDF kaydedilemedi. {error}')
        else:
            self.feedback.setText(f'Kaydedildi · {path.name}')
