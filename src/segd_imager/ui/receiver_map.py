"""Equal-scale receiver point maps shared by the on-screen QC report and PDF."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from html import escape
from math import floor, isfinite, log10

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF, QTextDocument

from segd_imager.qc.receiver_map import POSITION_TYPES
from segd_imager.qc.sensor_qc_combinations import COMBINATIONS
from segd_imager.render.viewport import axis_ticks


MAP_WIDTH = 656
MAX_MAP_WIDTH = 1440
_MAP_PIXEL_SCALE = 2
_POINT_COLOR = '#226bb7'
_STATUS_COLORS = {
    'unknown': '#596779',
    'pass': '#187251',
    'fail': '#b52b49',
    'unconfigured': '#8492a6',
}
_ALL_SENSOR_FAULTS = 'all_sensor_faults'
_ALL_SENSOR_LABEL = 'Tüm sensör hataları'
_SENSOR_STYLES = {
    'tilt': ('Tilt', '#c12e3c'),
    'leakage': ('Leakage', '#753da6'),
    'resistance': ('Resistance', '#226ab7'),
    'noise': ('Noise', '#0e7577'),
}
_SENSOR_TYPES = {
    'tilt_pct': 'tilt',
    'tilt_deg': 'tilt',
    'leakage_mohm': 'leakage',
    'leakage_ua': 'leakage',
    'resistance_ohm': 'resistance',
    'noise_rms': 'noise',
}
_COMBINATION_COLORS = {
    'tilt_resistance': '#c24083',
    'tilt_leakage': '#c66b14',
    'leakage_resistance': '#8a6608',
    'tilt_leakage_resistance': '#87503a',
}
_NEUTRAL_COLORS = {_POINT_COLOR, *(_STATUS_COLORS[key] for key in ('pass', 'unknown', 'unconfigured'))}


def _number(value, step):
    precision = min(6, max(0, -floor(log10(step))))
    return f'{value:.{precision}f}' if abs(value) < 1e10 else f'{value:.5g}'


@dataclass(frozen=True, slots=True)
class ReceiverMapGeometry:
    map_width: int
    map_height: int
    rect: QRectF
    center: tuple[float, float]
    metres_per_pixel: float
    bounds: tuple[float, float, float, float]


def receiver_map_geometry(positions, map_width=None, *, view_center=None, zoom=1.):
    """Compute projected bounds at the same metre-per-pixel scale on both axes."""
    if not positions or not isfinite(zoom) or zoom <= 0.:
        return None
    map_width = MAP_WIDTH if map_width is None else min(MAX_MAP_WIDTH, max(280, map_width))
    map_height = round(map_width / 1.8)
    eastings, northings = zip(*positions)
    left, right = min(eastings), max(eastings)
    bottom, top = min(northings), max(northings)
    rect = QRectF(104., 12., map_width - 124., map_height - 76.)
    metres_per_pixel = max(10. / min(rect.width(), rect.height()),
                           1.10 * (right - left) / rect.width(),
                           1.10 * (top - bottom) / rect.height()) / zoom
    mid_x, mid_y = (left / 2 + right / 2, bottom / 2 + top / 2) if view_center is None else view_center
    dx, dy = metres_per_pixel * rect.width() / 2, metres_per_pixel * rect.height() / 2
    lo_x, hi_x, lo_y, hi_y = mid_x - dx, mid_x + dx, mid_y - dy, mid_y + dy
    if (not all(map(isfinite, (lo_x, hi_x, lo_y, hi_y, hi_x - lo_x, hi_y - lo_y)))
            or lo_x >= hi_x or lo_y >= hi_y):
        return None
    return ReceiverMapGeometry(map_width, map_height, rect, (mid_x, mid_y), metres_per_pixel,
                               (lo_x, hi_x, lo_y, hi_y))


def draw_receiver_map(positions, statuses=None, *, failure_color=_STATUS_COLORS['fail'],
                      point_colors=None, map_width=None, view_center=None, zoom=1.):
    """Render at equal axis scales. An empty colour tuple omits a position's marker."""
    geometry = receiver_map_geometry(positions, map_width, view_center=view_center, zoom=zoom)
    if geometry is None:
        return None
    map_width, map_height = geometry.map_width, geometry.map_height
    rect, (mid_x, mid_y), metres_per_pixel = geometry.rect, geometry.center, geometry.metres_per_pixel
    lo_x, hi_x, lo_y, hi_y = geometry.bounds
    image = QImage(map_width * _MAP_PIXEL_SCALE, map_height * _MAP_PIXEL_SCALE, QImage.Format.Format_RGB32)
    image.fill(QColor('white'))
    painter = QPainter(image)
    try:
        painter.scale(_MAP_PIXEL_SCALE, _MAP_PIXEL_SCALE)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        font = QFont('Segoe UI')
        font.setPixelSize(11)
        painter.setFont(font)
        label = QColor('#405b72')
        grid = QPen(QColor('#dce5ed'), .8)
        center = rect.center()
        xs, x_step = axis_ticks(lo_x, hi_x, rect.width(), 100)
        ys, y_step = axis_ticks(lo_y, hi_y, rect.height(), 38)
        for tick in xs:
            x = center.x() + (tick - mid_x) / metres_per_pixel
            painter.setPen(grid)
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.setPen(label)
            painter.drawText(QRectF(x - 42, rect.bottom() + 5, 84, 16),
                             Qt.AlignmentFlag.AlignCenter, _number(tick, x_step))
        for tick in ys:
            y = center.y() - (tick - mid_y) / metres_per_pixel
            painter.setPen(grid)
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.setPen(label)
            painter.drawText(QRectF(27, y - 8, rect.left() - 33, 16),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             _number(tick, y_step))
        painter.setPen(QPen(QColor('#9faebc'), 1))
        painter.drawRect(rect)
        painter.save()
        painter.setClipRect(rect)
        if point_colors is None:
            if statuses is None:
                point_colors = ((_POINT_COLOR,) for _ in positions)
            else:
                palette = dict(_STATUS_COLORS, fail=failure_color)
                point_colors = ((palette[status],) for status in statuses)
        grouped = defaultdict(list)
        split = []
        for location, colors in zip(positions, point_colors, strict=True):
            x, y = location
            if not (lo_x <= x <= hi_x and lo_y <= y <= hi_y):
                continue
            if len(colors) == 1:
                grouped[colors[0]].append(location)
            elif colors:
                split.append((location, colors))
        marker_count = sum(len(coordinates) for coordinates in grouped.values()) + len(split)
        sparse = marker_count < 700
        width = 4.2 if sparse else 1.55
        # Known faults stay visible when neighbouring symbols overlap at report scale.
        for color in sorted(grouped, key=lambda value: value not in _NEUTRAL_COLORS):
            coordinates = grouped[color]
            pen = QPen(QColor(color), width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            # Limit the temporary Qt polygon size for large daily reports.
            for start in range(0, len(coordinates), 4096):
                points = QPolygonF([
                    QPointF(center.x() + (x - mid_x) / metres_per_pixel,
                            center.y() - (y - mid_y) / metres_per_pixel)
                    for x, y in coordinates[start:start + 4096]
                ])
                painter.drawPoints(points)
        if split:
            painter.setPen(Qt.PenStyle.NoPen)
            radius = 2.1 if sparse else 1.05
            for (x, y), colors in split:
                px = center.x() + (x - mid_x) / metres_per_pixel
                py = center.y() - (y - mid_y) / metres_per_pixel
                marker = QRectF(px - radius, py - radius, radius * 2, radius * 2)
                full_circle = 360 * 16
                for index, color in enumerate(colors):
                    start = index * full_circle // len(colors)
                    stop = (index + 1) * full_circle // len(colors)
                    painter.setBrush(QColor(color))
                    painter.drawPie(marker, 90 * 16 - start, start - stop)
        painter.restore()
        font.setPixelSize(12)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(label)
        painter.drawText(QRectF(rect.left(), rect.bottom() + 24, rect.width(), 20),
                         Qt.AlignmentFlag.AlignCenter, 'X · Doğu (m)')
        painter.save()
        painter.translate(14, rect.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-rect.height()/2, -9, rect.height(), 18),
                         Qt.AlignmentFlag.AlignCenter, 'Y · Kuzey (m)')
        painter.restore()
    finally:
        painter.end()
    return image


def update_map_choices(combo, data, current=None):
    """Keep a selected map criterion while refreshing the available measurements."""
    selected = combo.currentData() if current is None else current
    criteria = data.get('criteria', {}) if data else {}
    with QSignalBlocker(combo):
        combo.clear()
        combo.addItem('Aktif alıcılar', None)
        if any(key in _SENSOR_TYPES for key in criteria):
            combo.addItem(_ALL_SENSOR_LABEL, _ALL_SENSOR_FAULTS)
        combination_start = next((key for key in criteria if key in COMBINATIONS), None)
        for key, criterion in criteria.items():
            if key == combination_start and combo.count() > 1:
                combo.insertSeparator(combo.count())
            label = criterion['label']
            if key in COMBINATIONS:
                label = f'Ortak hata · {label}'
            if not criterion['configured']:
                label += ' · Sınır yok'
            combo.addItem(label, key)
        combo.setCurrentIndex(max(0, combo.findData(selected)))
        combo.setEnabled(bool(criteria))
    return combo.currentData()


def _failure_color(criterion):
    if criterion in _SENSOR_TYPES:
        return _SENSOR_STYLES[_SENSOR_TYPES[criterion]][1]
    return _COMBINATION_COLORS.get(criterion, _STATUS_COLORS['fail'])


def _legend(items):
    entries = [f'<span style="color:{color}">●</span> {label} {count}'
               for label, color, count in items]
    return '<p><b>Konum sayısı</b> &nbsp; ' + ' &nbsp; · &nbsp; '.join(entries) + '</p>'


def _all_sensor_view(layer, criteria):
    tracks = {}
    for metric, family in _SENSOR_TYPES.items():
        if metric in criteria:
            columns = tracks.setdefault(family, [])
            if metric in layer['outcomes']:
                columns.append(layer['outcomes'][metric])
    counts = Counter()
    point_colors = []
    for index in range(len(layer['positions'])):
        faults = [family for family, columns in tracks.items() if any(column[index] == 'fail' for column in columns)]
        point_colors.append(tuple(_SENSOR_STYLES[family][1] for family in faults))
        counts.update(faults)
    items = [(*_SENSOR_STYLES[family], counts[family] if columns else '—') for family, columns in tracks.items()]
    return point_colors, _legend(items) if items else ''


def receiver_layer_style(layer, criteria, criterion):
    """Return the marker colors and legend for a selected receiver-map criterion."""
    if criterion == _ALL_SENSOR_FAULTS:
        return _all_sensor_view(layer, criteria)
    selection = criteria.get(criterion)
    if selection is None:
        return None, ''
    failure_color = _failure_color(criterion)
    if selection['configured']:
        outcomes = layer['common_outcomes'] if criterion in COMBINATIONS else layer['outcomes']
        statuses = outcomes[criterion]
        colors = ((failure_color,) if status == 'fail' else () for status in statuses)
        count = statuses.count('fail')
    else:
        colors = (() for _ in layer['positions'])
        count = '—'
    return colors, _legend(((escape(selection['label']), failure_color, count),))


def receiver_map_section(document, data, *, criterion=None, daily=False, map_width=None):
    """Embed one figure per compatible coordinate frame and position type."""
    title = '<h2><a name="receiver-map">Aktif alıcı konumları</a></h2>'
    if not data:
        return title + '<p>Alıcı konum dökümü henüz hesaplanmadı.</p>'
    paragraphs = [title]
    all_faults = criterion == _ALL_SENSOR_FAULTS
    criteria = data.get('criteria', {})
    selection = criteria.get(criterion)
    common_fault = selection is not None and criterion in COMBINATIONS
    if all_faults:
        paragraphs.append(f'<p><b>Harita ölçütü</b> {_ALL_SENSOR_LABEL}</p>')
        sensor_criteria = [item for key, item in criteria.items() if key in _SENSOR_TYPES]
        if any(item['configured'] for item in sensor_criteria):
            paragraphs.append('<p>Her renk için doğrulanmış hata konumları sayılır. Bir konum birden fazla renk taşıyabilir.</p>')
            if daily:
                paragraphs.append('<p>Renkler gün boyunca gözlenen tekil hata türlerini gösterir. '
                                  'Eşzamanlı hatalar için ikili veya üçlü ortak hata ölçütünü seçin.</p>')
        if any(not item['configured'] for item in sensor_criteria):
            paragraphs.append('<p>— işareti, ölçüm sınırı girilmediğini gösterir.</p>')
    elif common_fault:
        if selection['configured']:
            paragraphs.append('<p>İşaretler, aynı atışın aynı alıcı kanalında seçili ölçümlerin tamamının '
                              'limit dışında kaldığı konumları gösterir.</p>')
        else:
            paragraphs.append('<p>Kombinasyonu değerlendirmek için her ölçüme en az bir sınır girin.</p>')
    elif selection is not None:
        if not selection['configured']:
            paragraphs.append('<p>Bu ölçümü değerlendirmek için en az bir sınır girin.</p>')
        elif daily:
            paragraphs.append('<p>İşaretler, seçili ölçümün en az bir atışta limit dışı kaldığı konumları gösterir.</p>')
    if not data['complete']:
        paragraphs.append('<p>Ham iz doğrulaması eksik. Harita yalnız doğrulanan atış ve izleri kapsar.</p>')
    active = data['active_observations']
    located = data['located_observations']
    missing = data['missing_observations']
    if not active:
        if data['complete']:
            paragraphs.append('<p>QC paydasına giren aktif sismik iz bulunamadı.</p>')
        return ''.join(paragraphs)
    paragraphs.append(f'<p>SEG-D başlığı · Konumu okunan {located}/{active} aktif iz gözlemi'
                      + (f' · Konumu kullanılamayan {missing}' if missing else '') + '</p>')
    if not located:
        paragraphs.append('<p>Bu kapsamda haritaya uygun metrik koordinat bulunamadı.</p>')
        return ''.join(paragraphs)
    for index, layer in enumerate(data['layers']):
        positions = layer['positions']
        kind = POSITION_TYPES[layer['position_type']]
        frame = f' · Koordinat grubu {index + 1}' if len(data['layers']) > 1 else ''
        lines = len(layer['receiver_lines'])
        line_text = f' · {lines} alıcı hattı' if lines else ''
        paragraphs.append(f'<p><b>{kind} konumlar{frame}</b> · {len(positions)} ayrı konum'
                          f' · {layer["observations"]} iz gözlemi{line_text}</p>')
        point_colors, legend = receiver_layer_style(layer, criteria, criterion)
        image = draw_receiver_map(positions, point_colors=point_colors, map_width=map_width)
        if image is None:
            paragraphs.append('<p>Koordinat aralığı ortak metrik ölçekte çizilemedi.</p>')
            continue
        url = QUrl(f'qc:/receiver-map/{index}')
        document.addResource(QTextDocument.ResourceType.ImageResource, url, image)
        width, height = image.width() // _MAP_PIXEL_SCALE, image.height() // _MAP_PIXEL_SCALE
        paragraphs.append(f'<p align="center"><img src="{url.toString()}" width="{width}" height="{height}" /></p>')
        if legend:
            paragraphs.append(legend)
    return ''.join(paragraphs)
