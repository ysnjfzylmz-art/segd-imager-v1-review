"""PNG round trip, non-occluding footer and atomic/source-safe writes."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from segd_imager.export.image_snapshot import PNG_METADATA_KEY, compose_snapshot, write_snapshot
from segd_imager.ui.app import configure_app


class ImageSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        # Other UI tests set this before constructing the shared QApplication.
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        cls.app = QApplication.instance() or QApplication([])
        configure_app(cls.app)

    def snapshot(self, source=None, lines=None):
        base = QImage(1000, 140, QImage.Format.Format_RGB32)
        base.fill(QColor('#28678f'))
        base.setPixelColor(8, 8, QColor('#c16335'))
        sources = ()
        if source is not None:
            stat = source.stat()
            sources = ((str(source), (stat.st_size, stat.st_mtime_ns)),)
        return base, compose_snapshot(base, {'test': 'İşlem kaydı'}, lines or ['Atış 307 · RMS 0–20 %', 'Türkçe: eğim, görüntü'], sources=sources)

    def test_footer_outside_plot_bottom_right_and_png_metadata_unicode_round_trip(self):
        with TemporaryDirectory() as folder:
            source = Path(folder)/'source.segd'
            source.write_bytes(b'unchanged seismic source')
            base, snap = self.snapshot(source)
            target = write_snapshot(Path(folder)/'görüntü', snap)
            loaded = QImage(target)
            self.assertFalse(loaded.isNull())
            self.assertEqual(loaded.width(), base.width())
            self.assertGreater(loaded.height(), base.height())
            top = loaded.copy(0, 0, base.width(), base.height()).convertToFormat(QImage.Format.Format_RGB32)
            self.assertEqual(bytes(top.constBits()), bytes(base.constBits()))
            data = json.loads(loaded.text(PNG_METADATA_KEY))
            self.assertEqual(data['test'], 'İşlem kaydı')
            self.assertEqual(data['source_files'][0]['sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
            x, y, w, h = data['footer']['rect_pixels']
            self.assertGreaterEqual(y, base.height())
            self.assertGreater(x, 0)
            self.assertLessEqual(x+w, loaded.width())
            self.assertLessEqual(y+h, loaded.height())
            self.assertIn('eğim', loaded.text('Description'))
            self.assertFalse(data['numeric_samples_included'])

    def test_source_changed_or_protected_target_never_overwritten(self):
        with TemporaryDirectory() as folder:
            source = Path(folder)/'source.png'
            source.write_bytes(b'seismic source with nonstandard extension')
            _, snap = self.snapshot(source)
            before = source.read_bytes()
            with self.assertRaisesRegex(ValueError, 'kaynak'):
                write_snapshot(source, snap)
            self.assertEqual(source.read_bytes(), before)
            source.write_bytes(before+b'changed')
            with self.assertRaisesRegex(ValueError, 'değişti'):
                write_snapshot(Path(folder)/'output.png', snap)
            self.assertFalse((Path(folder)/'output.png').exists())

    def test_failed_write_keeps_previous_output_and_no_partial_file(self):
        class FailedWriter:
            def __init__(self, device, fmt): self.device = device
            def setCompression(self, n): pass
            def write(self, image):
                self.device.write(b'partial')
                return False
            def errorString(self): return 'injected write failure'
        with TemporaryDirectory() as folder:
            target = Path(folder)/'existing.png'
            target.write_bytes(b'old image')
            _, snap = self.snapshot()
            with patch('segd_imager.export.image_snapshot.QImageWriter', FailedWriter):
                with self.assertRaisesRegex(OSError, 'injected'):
                    write_snapshot(target, snap)
            self.assertEqual(target.read_bytes(), b'old image')
            self.assertEqual({p.name for p in Path(folder).iterdir()}, {'existing.png'})

    def test_cancel_extension_and_metadata_budget(self):
        _, snap = self.snapshot()
        with TemporaryDirectory() as folder:
            target = Path(folder)/'out.png'
            cancel = Event()
            cancel.set()
            with self.assertRaisesRegex(OSError, 'iptal'):
                write_snapshot(target, snap, cancel=cancel)
            self.assertFalse(target.exists())
            with self.assertRaises(ValueError):
                write_snapshot(Path(folder)/'raw.segd', snap)
            with patch('segd_imager.export.image_snapshot.MAX_METADATA_BYTES', 1):
                with self.assertRaisesRegex(ValueError, 'bütçesi'):
                    write_snapshot(target, snap)
            self.assertFalse(target.exists())

    def test_long_words_wrap_without_plot_occlusion_and_metadata_is_frozen(self):
        base = QImage(400, 120, QImage.Format.Format_RGB32)
        base.fill(QColor('white'))
        state = {'gain': 2}
        short = compose_snapshot(base, state, ['Short note'])
        long = compose_snapshot(base, state, ['A'*600+' · Türkçe'])
        state['gain'] = 10
        self.assertEqual(short.metadata['gain'], 2)
        self.assertGreater(long.image.height(), short.image.height())
        self.assertGreaterEqual(long.metadata['footer']['rect_pixels'][1], base.height())
        with patch('segd_imager.export.image_snapshot.MAX_PIXELS', 10):
            with self.assertRaisesRegex(ValueError, 'bütçesi'):
                compose_snapshot(base, {}, ['note'])

    def test_high_dpi_preserves_physical_plot_pixels(self):
        base = QImage(800, 300, QImage.Format.Format_RGB32)
        base.fill(QColor('#315878'))
        base.setDevicePixelRatio(2.)
        snap = compose_snapshot(base, {}, ['High DPI · görünüm'], dpr=2.)
        top = snap.image.copy(0, 0, 800, 300)
        self.assertEqual(bytes(top.constBits()), bytes(base.constBits()))
        self.assertEqual(snap.image.width(), 800)
        self.assertEqual(snap.metadata['image']['source_device_pixel_ratio'], 2.)
