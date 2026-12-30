"""Lossless view snapshots with a non-occluding footer and PNG provenance."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from threading import Event

from PySide6.QtCore import QIODevice, QRectF, QSaveFile
from PySide6.QtGui import QColor, QFont, QImage, QImageWriter, QPainter, QTextDocument, QTextOption

from segd_imager import __version__


ALGORITHM_VERSION = 'annotated-view-png-1'
PNG_METADATA_KEY = 'segd_imager.provenance'
MAX_PIXELS = 32_000_000
MAX_METADATA_BYTES = 2*1024*1024


@dataclass(frozen=True)
class ImageSnapshot:
    image: QImage
    metadata: dict
    sources: tuple[tuple[str, tuple[int, int]], ...]


def compose_snapshot(base: QImage, metadata: dict, lines, *, dpr=1., sources=()):
    """Keep all plot pixels; append a right-anchored, wrapped footer below."""
    if base.isNull() or base.width()*base.height() > MAX_PIXELS or not math.isfinite(dpr) or dpr <= 0:
        raise ValueError('Görüntü boş veya görüntü bütçesi aşıldı.')
    note = '\n'.join(lines)
    if len(note) > 100_000:
        raise ValueError('İşlem notu bütçesi aşıldı.')
    payload = deepcopy(metadata)
    payload.update(schema_version=1, export_algorithm=ALGORITHM_VERSION,
                   application_version=__version__, numeric_samples_included=False,
                   artifact_kind='display_image_not_numeric_seismic_data')
    margin = max(8, round(12*dpr))
    box_width = min(base.width()-2*margin, round(760*dpr))
    if box_width < 120:
        raise ValueError('İşlem notu için görüntü genişliği yetersiz.')
    document = QTextDocument()
    document.setDocumentMargin(0)
    font = QFont('Segoe UI')
    font.setPixelSize(max(10, round(12*dpr)))
    document.setDefaultFont(font)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    document.setDefaultTextOption(option)
    document.setPlainText(note)
    document.setTextWidth(box_width-2*margin)
    box_height = math.ceil(document.size().height())+2*margin
    output_height = base.height()+box_height+2*margin
    if base.width()*output_height > MAX_PIXELS:
        raise ValueError('İşlem notuyla birlikte görüntü bütçesi aşıldı.')
    result = QImage(base.width(), output_height, QImage.Format.Format_RGB32)
    if result.isNull():
        raise ValueError('Görüntü için bellek ayrılamadı.')
    result.fill(QColor('white'))
    result.setDotsPerMeterX(base.dotsPerMeterX())
    result.setDotsPerMeterY(base.dotsPerMeterY())
    source = base.copy()
    source.setDevicePixelRatio(1.)
    painter = QPainter(result)
    painter.drawImage(0, 0, source)
    left = base.width()-margin-box_width
    top = base.height()+margin
    painter.setPen(QColor('#cfd9e3'))
    painter.setBrush(QColor('#f5f8fb'))
    painter.drawRoundedRect(QRectF(left, top, box_width, box_height), 5*dpr, 5*dpr)
    painter.translate(left+margin, top+margin)
    document.drawContents(painter)
    painter.end()
    payload['footer'] = dict(text=note, position='bottom_right_outside_plot',
                             rect_pixels=[left, top, box_width, box_height])
    payload['image'] = dict(plot_pixels=[base.width(), base.height()],
                            output_pixels=[result.width(), result.height()], source_device_pixel_ratio=dpr)
    result.setText('Description', note)
    result.setText('Software', f'SEG-D Imager {__version__}')
    return ImageSnapshot(result, payload, tuple(sources))


def capture_snapshot(widget, metadata, lines, *, sources=()):
    """Run on the GUI thread, before a file dialog can change the live view."""
    dpr = float(widget.devicePixelRatioF())
    if widget.width()*widget.height()*dpr*dpr > MAX_PIXELS:
        raise ValueError('Aktif görünüm görüntü bütçesini aşıyor.')
    pixmap = widget.grab()
    return compose_snapshot(pixmap.toImage(), metadata, lines, dpr=float(pixmap.devicePixelRatio()), sources=sources)


def _cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise OSError('Görüntü kaydı iptal edildi.')


def write_snapshot(path, snapshot: ImageSnapshot, *, protected_paths=(), cancel: Event | None = None):
    """Hash the captured source version, then atomically write one PNG file.

    No source arrays are serialized. A changed source version rejects export.
    Fonts/widget painting is already complete; this function may run in a worker.
    """
    target = Path(path).expanduser()
    if not target.suffix:
        target = target.with_suffix('.png')
    target = target.resolve()
    protected = {str(Path(p).resolve()).casefold() for p in protected_paths}
    protected.update(str(Path(p).resolve()).casefold() for p, _ in snapshot.sources)
    if target.suffix.casefold() != '.png' or str(target).casefold() in protected:
        raise ValueError('Ayrı bir .png dosyası seçin; kaynak dosyanın üzerine yazılamaz.')
    payload = deepcopy(snapshot.metadata)
    checksums = []
    for filename, expected in snapshot.sources:
        _cancelled(cancel)
        source = Path(filename)
        stat = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != tuple(expected):
            raise ValueError('Kaynak dosya yüklemeden sonra değişti; görüntü kaydı durduruldu.')
        checksum = hashlib.sha256()
        with source.open('rb') as stream:
            while block := stream.read(1024*1024):
                _cancelled(cancel)
                checksum.update(block)
        stat = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != tuple(expected):
            raise ValueError('Kaynak hash hesaplanırken değişti; görüntü kaydı durduruldu.')
        checksums.append(dict(file_name=source.name, sha256=checksum.hexdigest(),
                              size_bytes=expected[0], mtime_ns=expected[1]))
    payload['source_files'] = checksums
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    if len(text.encode('utf-8')) > MAX_METADATA_BYTES:
        raise ValueError('PNG işlem kaydı bütçesi aşıldı.')
    image = snapshot.image.copy()
    image.setText(PNG_METADATA_KEY, text)
    device = QSaveFile(str(target))
    if not device.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(device.errorString())
    try:
        _cancelled(cancel)
        writer = QImageWriter(device, b'png')
        writer.setCompression(6)
        if not writer.write(image):
            raise OSError(writer.errorString())
        _cancelled(cancel)
        for filename, expected in snapshot.sources:
            stat = Path(filename).stat()
            if (stat.st_size, stat.st_mtime_ns) != tuple(expected):
                raise ValueError('Kaynak kayıt sırasında değişti; görüntü kaydı durduruldu.')
        if not device.commit():
            raise OSError(device.errorString())
    except Exception:
        device.cancelWriting()
        raise
    return str(target)
