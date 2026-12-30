"""Paired raw/band viewing contracts; all data are independent byte fixtures."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
from PySide6.QtCore import QPoint,Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication,QLabel,QStackedWidget

from segd_imager.ui.app import MainWindow,configure_app
from segd_imager.ui.imageexport import main_snapshot
from segd_imager.render.field_filter import FieldFilter, FilterRecipe
from segd_imager.render.gain import GainParameters
from tests.fixture_factory import record


class MainViewFixtureCase(unittest.TestCase):
    fullscreen_on_load = False

    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        configure_app(cls.app)

    def setUp(self):
        self.qt_errors=[]
        previous_hook=sys.excepthook
        sys.excepthook=lambda kind,error,tb:self.qt_errors.append(f'{kind.__name__}: {error}')
        self.addCleanup(setattr,sys,'excepthook',previous_hook)
        self.tmp=TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.window=MainWindow(fullscreen_on_load=self.fullscreen_on_load, all_traces_on_load=False)
        self.window.resize(1366,768)
        self.window.show()
        self.window.set_display_preset('qc')

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self.tmp.cleanup()
        self.assertFalse(self.qt_errors,'Unhandled Qt slot errors: '+'; '.join(self.qt_errors))

    def wait_idle(self):
        deadline=time.monotonic()+20
        while self.window._workers or self.window._pending_paths:
            self.app.processEvents()
            time.sleep(.005)
            self.assertLess(time.monotonic(),deadline,'Comparison worker timeout')
        self.app.processEvents()

    def select_control_toolbar(self,toolbar):
        for key,page in self.window.context_pages.items():
            if page is toolbar or page.isAncestorOf(toolbar):
                self.window.open_context(key)
                self.app.processEvents()
                return
        self.fail(f'No context category contains {toolbar.objectName()}')

    def add_records(self,channels=12,count=1):
        t=np.arange(2400)*.001
        signal=30*np.sin(2*np.pi*2*t)+np.sin(2*np.pi*60*t)
        paths=[self.root/f'shot{i}.sgd' for i in range(1,count+1)]
        for index,path in enumerate(paths,1):
            path.write_bytes(record(ffid=index,channels=channels,
                values=tuple(signal/index),dt_us=1000))
        self.source_digests={path:hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        self.window.add_paths(paths)
        self.wait_idle()
        return paths

    def apply_fixed_gain(self, value):
        self.assertTrue(self.window.apply_gain_settings(GainParameters(), fixed_factor=value, method='fixed'))
        self.app.processEvents()

    def assert_views_equal(self):
        left,right=self.window.raw_waveform,self.window.waveform
        self.assertIs(left.preview,right.preview)
        np.testing.assert_allclose(left.window,right.window,atol=1e-12)
        np.testing.assert_allclose(left.trace_window,right.trace_window,atol=1e-12)
        self.assertEqual(left.selected_trace,right.selected_trace)

    def assert_readonly_pair(self):
        left,right=self.window.raw_waveform,self.window.waveform
        self.assertIs(left.preview,right.preview)
        for raw,active in zip(left.preview.samples,right.preview.samples):
            self.assertIs(raw,active)
            self.assertFalse(raw.flags.writeable)

    def caption_text(self):
        return ' '.join(label.text() for label in self.window.comparison.findChildren(QLabel))


class ComparisonUITests(MainViewFixtureCase):
    def setUp(self):
        super().setUp()
        self.window.open_field_comparison()
        self.app.processEvents()

    def test_optional_pair_same_preview_readonly_and_raw_source(self):
        paths=self.add_records()
        digest=self.source_digests[paths[0]]
        self.assertTrue(self.window.compare_button.isChecked())
        self.assertIsInstance(self.window.comparison.stack,QStackedWidget)
        self.assertFalse(self.window.raw_waveform.isVisible())
        self.assertTrue(self.window.waveform.isVisible())
        self.assertEqual(self.window.amplitude_mode.currentData(),'shared')
        self.assertEqual(self.window.comparison.active_tab,'processed')
        self.assertEqual(self.window.waveform.width(),self.window.comparison.width())
        self.assertEqual(self.window.clip_spin.value(),1.5)
        self.assertFalse(self.window.raw_waveform.band_enabled)
        self.assertTrue(self.window.waveform.band_enabled)
        self.assert_readonly_pair()
        self.assert_views_equal()
        before=[a.copy() for a in self.window.waveform.preview.samples]
        self.apply_fixed_gain(2.25)
        self.window.clip_spin.setValue(.8)
        self.app.processEvents()
        for actual,expected in zip(self.window.waveform.preview.samples,before):
            np.testing.assert_array_equal(actual,expected)
        self.assertEqual(digest,hashlib.sha256(paths[0].read_bytes()).hexdigest())

    def test_two_way_zoom_pan_and_mouse_trace_selection(self):
        self.add_records()
        left,right=self.window.raw_waveform,self.window.waveform
        left.set_view((.3,1.1),(2.,10.))
        self.assert_views_equal()
        right.zoom(.7,time_fraction=.2)
        right.set_view(trace_window=(3.,9.))
        self.assert_views_equal()
        left.zoom(.8,trace_fraction=.7,horizontal=True)
        self.assert_views_equal()
        for wave,index in ((left,4),(right,6)):
            QTest.keyClick(self.window.comparison.active_waveform, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertTrue(wave.isVisible())
            rect=wave.plot_rect()
            lo,hi=wave.trace_window
            position=QPoint(round(rect.left()+(index+.5-lo)/(hi-lo)*rect.width()),
                            round(rect.center().y()))
            QTest.mouseClick(wave,Qt.MouseButton.LeftButton,pos=position)
            self.app.processEvents()
            self.assertEqual(left.selected_trace,index)
            self.assertEqual(right.selected_trace,index)
            self.assertEqual(self.window.spectrum.trace.value(),index+1)

    def test_shared_amplitude_gain_clip_and_disabled_per_trace(self):
        self.add_records()
        left,right=self.window.raw_waveform,self.window.waveform
        # The input includes a much stronger 2 Hz component. Its attenuation
        # must remain visible instead of being undone by a separate P98 scale.
        self.assertGreater(left.native_scale,right.native_scale*5)
        self.assertEqual(left.scale,left.native_scale)
        self.assertEqual(right.scale,left.native_scale)
        self.assertFalse(left.per_trace)
        self.assertFalse(right.per_trace)
        self.assertFalse(self.window.normalization.isEnabled())
        self.assertFalse(self.window.aspect_lock.isEnabled())
        self.apply_fixed_gain(1.75)
        self.window.clip_spin.setValue(.6)
        self.app.processEvents()
        self.assertEqual(left.gain,1.75)
        self.assertEqual(right.gain,1.75)
        self.assertEqual(left.clip,.6)
        self.assertEqual(right.clip,.6)
        self.assertEqual(left.scale,right.scale)
        self.assertTrue(all(value==left.scale for value in left.trace_scales))
        self.assertTrue(all(value==right.scale for value in right.trace_scales))

    def test_independent_scales_are_explicit_in_caption_and_export(self):
        self.add_records()
        combo=self.window.amplitude_mode
        combo.setCurrentIndex(combo.findData('independent'))
        self.app.processEvents()
        left,right=self.window.raw_waveform,self.window.waveform
        self.assertEqual(left.scale,left.native_scale)
        self.assertEqual(right.scale,right.native_scale)
        self.assertGreater(left.scale,right.scale*5)
        self.assertTrue(any(word in self.caption_text().casefold()
                            for word in ('bağımsız','independent','ayrı p98','ayri p98')))
        report_path=self.root/'comparison.json'
        self.window.write_report(report_path)
        display=json.loads(report_path.read_text(encoding='utf-8'))['display']
        self.assertTrue(display['context_ui']['agc_engine_available'])
        report=display['comparison']
        schema=json.loads((Path(__file__).resolve().parents[1]/'src/segd_imager/render/paired_view_schema.json').read_text(encoding='utf-8'))
        self.assertEqual(report['algorithm_version'], schema['algorithm_version'])
        self.assertEqual(report['active_tab'], schema['parameters']['active_tab']['on_enable'])
        self.assertEqual(report['single_trace_pitch_requested'], schema['parameters']['single_trace_pitch']['default'])
        self.assertEqual(report,json.loads(json.dumps(self.window.comparison.report())))
        serialized=json.dumps(report,ensure_ascii=False)
        self.assertIn('independent',serialized)
        self.assertIn(left.preview.record_uid,serialized)
        self.assertIn('raw',serialized.casefold())
        self.assertIn('band',serialized.casefold())
        self.assertIn('processing',serialized.casefold())
        self.assertEqual(report['layout'],'tabs')
        self.assertEqual(report['active_tab'],'processed')
        self.assertEqual(report['canvas_width'],right.width())
        self.assertEqual(set(report['panels']),{'raw','band'})
        for panel in report['panels'].values():
            self.assertEqual(panel['record_uid'],left.preview.record_uid)
            self.assertFalse(panel['processing_input'])
        self.assert_readonly_pair()

    def test_gain_clip_and_amplitude_mode_do_not_repeat_spectrum_fft(self):
        self.add_records()
        before=self.window.spectrum.plot.curves
        with patch('numpy.fft.rfft',side_effect=AssertionError('Display coordinates repeated FFT')), \
             patch('segd_imager.ui.waveform.bandpass_display',side_effect=AssertionError('Display coordinates repeated band')):
            self.apply_fixed_gain(.75)
            self.window.clip_spin.setValue(.6)
            self.window.amplitude_mode.setCurrentIndex(self.window.amplitude_mode.findData('independent'))
            self.window.amplitude_mode.setCurrentIndex(self.window.amplitude_mode.findData('shared'))
            self.app.processEvents()
        self.assertIs(self.window.spectrum.plot.curves,before)
        self.assertFalse(self.qt_errors)

    def test_invalid_band_preserves_raw_branch_and_can_return_to_raw(self):
        self.add_records()
        left,right=self.window.raw_waveform,self.window.waveform
        raw=[a.copy() for a in left.preview.samples]
        right.set_band(True, (10., 15., 180., 600.))
        self.app.processEvents()
        self.assertIn('Nyquist',right.display_status['error'])
        self.assertIsNone(left.display_status['error'])
        QTest.keyClick(right, Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertTrue(left.isVisible())
        self.assertEqual(main_snapshot(self.window).metadata['comparison']['active_tab'], 'raw')
        self.assertTrue(all(np.isfinite(a).all() for a in left.display_samples))
        self.assertTrue(all(np.isnan(a).all() for a in right.display_samples))
        self.window.set_display_preset('raw')
        self.app.processEvents()
        self.assertFalse(left.band_enabled)
        self.assertFalse(right.band_enabled)
        self.assertIsNone(right.display_status['error'])
        for left_a,right_a,expected in zip(left.display_samples,right.display_samples,raw):
            np.testing.assert_array_equal(left_a,expected)
            np.testing.assert_array_equal(right_a,expected)
        self.assert_views_equal()

    def test_shot_page_shared_identity_and_view_are_retained(self):
        paths=self.add_records(channels=205,count=2)
        digests=[self.source_digests[path] for path in paths]
        left,right=self.window.raw_waveform,self.window.waveform
        right.set_view((.4,1.05),(0.,96.))
        reference=left.native_scale
        self.window.page_next.click()
        self.wait_idle()
        self.assertEqual(right.preview.trace_start,96)
        self.assert_readonly_pair()
        self.assert_views_equal()
        np.testing.assert_allclose(right.window,(.4,1.05))
        self.window.shot_next.click()
        self.wait_idle()
        self.assertEqual(self.window.selected.ffid,2)
        self.assertEqual(right.preview.record_uid,self.window.selected.uid)
        self.assertEqual(right.preview.trace_start,96)
        np.testing.assert_allclose(right.window,(.4,1.05))
        self.assertEqual(left.native_scale,reference)
        self.assertEqual(right.scale,reference)
        self.assert_readonly_pair()
        self.assert_views_equal()
        self.assertEqual(digests,[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths])

    def test_comparison_toggle_layout_and_resize_do_not_change_data_window(self):
        self.add_records()
        left,right=self.window.raw_waveform,self.window.waveform
        right.set_view((.4,1.05),(1.25,10.25))
        window,trace_window=right.window,right.trace_window
        self.window.comparison.tabs.setCurrentIndex(1)
        self.window.resize(1600,950)
        self.app.processEvents()
        self.assert_views_equal()
        self.assertEqual(right.window,window)
        self.assertEqual(right.trace_window,trace_window)
        self.window.compare_button.setChecked(False)
        self.app.processEvents()
        self.assertFalse(left.isVisible())
        self.assertTrue(right.isVisible())
        self.assertEqual(right.window,window)
        self.assertEqual(right.trace_window,trace_window)
        self.assertEqual(right.scale,right.native_scale)
        right.set_view((.6,1.2),(2.,9.))
        self.window.compare_button.setChecked(True)
        self.app.processEvents()
        self.assertFalse(left.isVisible())
        self.assertTrue(right.isVisible())
        self.assert_views_equal()
        np.testing.assert_allclose(right.window,(.6,1.2))
        np.testing.assert_allclose(right.trace_window,(2.,9.))

    def test_filter_only_comparison_requires_compatible_gain_and_keeps_view(self):
        self.add_records()
        wave=self.window.waveform
        self.window.compare_button.setChecked(False)
        self.assertTrue(self.window.apply_gain_settings(GainParameters(), method='legacy_trace'))
        self.window.aspect_lock.setChecked(True)
        self.app.processEvents()
        wave.set_view((.4,1.05),(1.,10.))
        view=wave.window,wave.trace_window
        self.assertTrue(wave.per_trace)
        self.window.open_field_comparison()
        self.app.processEvents()
        self.assertFalse(self.window.compare_button.isChecked())
        self.assertTrue(wave.per_trace)
        self.assertEqual(self.window._applied_gain_method,'legacy_trace')
        self.assertEqual((wave.window,wave.trace_window),view)
        self.assertTrue(wave.aspect_locked)

        self.assertTrue(self.window.apply_gain_settings(GainParameters(),method='off'))
        self.window.open_field_comparison()
        self.app.processEvents()
        self.assertTrue(self.window.compare_button.isChecked())
        self.assertFalse(wave.per_trace)
        self.assertFalse(wave.aspect_locked)
        self.assert_views_equal()
        self.window.compare_button.setChecked(False)
        self.app.processEvents()
        self.assertEqual(self.window._applied_gain_method,'off')
        self.assertEqual(self.window.normalization.currentData(),'global')
        self.assertFalse(self.window.normalization.isEnabled())
        self.assertTrue(self.window.aspect_lock.isChecked())
        self.assertTrue(self.window.aspect_lock.isEnabled())
        self.assertFalse(wave.per_trace)
        self.assertEqual((wave.window,wave.trace_window),view)

    def test_empty_amplitudes_wait_for_valid_shared_reference(self):
        t=np.arange(1200)*.001
        valid=np.sin(2*np.pi*60*t)
        paths=[self.root/f'shot{i}.sgd' for i in range(1,4)]
        for index,(path,values) in enumerate(zip(paths,(np.zeros(1200),np.full(1200,np.nan),valid)),1):
            path.write_bytes(record(ffid=index,channels=4,values=tuple(values),dt_us=1000))
        digests=[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        self.window.add_paths(paths)
        self.wait_idle()
        left,right=self.window.raw_waveform,self.window.waveform
        for ffid in (1,2):
            self.assertEqual(self.window.selected.ffid,ffid)
            self.assertFalse(left.native_scale_usable)
            self.assertIsNone(left.reference_source)
            self.assertIsNone(left.reference_scale)
            self.assertEqual(left.display_status['amplitude_scope'],'awaiting_reference')
            self.assertIsNone(right.display_status['comparison_reference'])
            self.assertIn('bekl',self.caption_text().casefold())
            self.assert_readonly_pair()
            if ffid==1:
                self.assertTrue(all(np.count_nonzero(a)==0 for a in left.preview.samples))
            else:
                self.assertTrue(all(np.isnan(a).all() for a in left.preview.samples))
            self.window.shot_next.click()
            self.wait_idle()
        self.assertEqual(self.window.selected.ffid,3)
        self.assertTrue(left.native_scale_usable)
        self.assertEqual(left.reference_source,left.preview.record_uid)
        self.assertGreater(left.reference_scale,0.)
        self.assertEqual(left.scale,right.scale)
        self.assertEqual(right.display_status['comparison_reference']['value'],left.native_scale)
        self.assertEqual(digests,[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths])


class SingleMainViewTests(MainViewFixtureCase):
    def test_fullscreen_tab_and_mouse_switch_one_canvas_without_reprocessing(self):
        self.add_records()
        w, p, raw = self.window, self.window.waveform, self.window.raw_waveform
        v = w.comparison
        w.single_trace_pitch.setCurrentIndex(w.single_trace_pitch.findData(8.))
        p.set_view((.25, 1.25), (1., 10.))
        self.apply_fixed_gain(2.)
        w.processed_comparison_action.trigger()
        self.app.processEvents()
        self.assertTrue(w.isFullScreen())
        self.assertEqual([v.tabs.tabText(i) for i in range(v.tabs.count())], ['Filtreli', 'Ham'])
        self.assertTrue(v.tabs.isVisible())
        self.assertTrue(p.hasFocus())
        self.assertEqual(p.width(), v.width())
        self.assertEqual(p.gain, 2.)
        self.assertEqual(raw.gain, 1.)
        self.assertEqual((p.window, p.trace_window), ((.25, 1.25), (1., 10.)))
        QTest.mouseClick(p, Qt.MouseButton.LeftButton, pos=p.plot_rect().center().toPoint())
        pin = p.inspection_sample
        self.assertIsNotNone(pin)
        rect = p.mapToGlobal(QPoint()), p.size()
        preview, samples = p.preview, p.display_samples
        with patch.object(w, 'request_record_preview', side_effect=AssertionError('Reload')), \
             patch.object(p, '_refresh_scale', side_effect=AssertionError('Filter/Gain refresh')), \
             patch.object(raw, '_refresh_scale', side_effect=AssertionError('Raw refresh')), \
             patch('numpy.fft.rfft', side_effect=AssertionError('Spectrum FFT')):
            for index in (1, 0, 1, 0):
                QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Tab)
                self.app.processEvents()
                active, hidden = (raw, p) if index else (p, raw)
                self.assertEqual(v.tabs.currentIndex(), index)
                self.assertTrue(active.isVisible() and active.hasFocus())
                self.assertFalse(hidden.isVisible())
                self.assertEqual((active.mapToGlobal(QPoint()), active.size()), rect)
                self.assertEqual(active.inspection_sample, pin)
                self.assertIs(active.preview, preview)
                self.assertIs(p.display_samples, samples)
                self.assert_views_equal()
        QTest.mouseClick(v.tabs, Qt.MouseButton.LeftButton, pos=v.tabs.tabRect(1).center())
        self.app.processEvents()
        self.assertTrue(raw.isVisible() and raw.hasFocus())
        raw.zoom(.6, both_axes=True)
        self.assert_views_equal()
        QTest.mouseClick(v.tabs, Qt.MouseButton.LeftButton, pos=v.tabs.tabRect(0).center())
        self.app.processEvents()
        self.assertTrue(p.isVisible() and p.hasFocus())
        self.assert_views_equal()
        w.amplitude_factor.setFocus()
        QTest.keyClick(w.amplitude_factor, Qt.Key.Key_Tab)
        self.assertEqual(v.active_tab, 'processed')
        w.processed_comparison_action.trigger()
        self.app.processEvents()
        self.assertFalse(v.tabs.isVisible())
        self.assertFalse(w.isFullScreen())
        self.assertLess(p.width(), v.width())

    def test_selection_drawn_on_raw_tab_is_shared_and_escape_preserves_fullscreen(self):
        self.add_records()
        w, raw, p = self.window, self.window.raw_waveform, self.window.waveform
        w.focus_button.setChecked(True)
        w.open_processed_comparison()
        self.app.processEvents()
        QTest.keyClick(p, Qt.Key.Key_Tab)
        w.region_mode_button.click()
        self.app.processEvents()
        self.assertTrue(raw.hasFocus() and raw.region_mode)
        rect = raw.plot_rect()
        start, end = (QPoint(round(rect.x()+f*rect.width()), round(rect.y()+f*rect.height()))
                      for f in (.2, .8))
        QTest.mousePress(raw, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(raw, end, delay=5)
        QTest.mouseRelease(raw, Qt.MouseButton.LeftButton, pos=end)
        self.app.processEvents()
        self.assertIsNotNone(raw.region)
        self.assertEqual(raw.region, p.region)
        spectrum = w.spectrum.region_result
        self.assertIsNotNone(spectrum)
        w.details_button.setChecked(False)
        w.activateWindow()
        raw.setFocus()
        self.app.processEvents()
        QTest.keyClick(raw, Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertTrue(p.isVisible())
        self.assertEqual(raw.region, p.region)
        self.assertIs(w.spectrum.region_result, spectrum)
        QTest.keyClick(p, Qt.Key.Key_Escape)
        self.app.processEvents()
        self.assertIsNone(raw.region)
        self.assertIsNone(p.region)
        self.assertFalse(raw.region_mode or p.region_mode)
        w.open_processed_comparison(False)
        self.app.processEvents()
        self.assertTrue(w.isFullScreen())

    def test_interactive_inspection_keeps_raw_tab_when_applying_filter_and_gain(self):
        paths = self.add_records(count=2)
        w, left, right = self.window, self.window.raw_waveform, self.window.waveform
        right.set_view((.15, 1.1), (0., 12.))
        action = next(item for item in w.application_menus['inceleme'].actions()
                      if item.text() == 'Ham / işlenmiş karşılaştır')
        action.trigger()
        self.app.processEvents()
        self.assertTrue(action.isChecked())
        self.assertEqual(w.comparison.purpose, 'raw_processed')
        self.assert_readonly_pair()
        self.assert_views_equal()
        self.assertEqual(left.gain, 1.)
        self.assertFalse(left.center_dc)
        self.assertFalse(left.reference_locked)
        self.assertIs(left.display_samples[0], left.preview.samples[0])
        w.comparison.tabs.setCurrentIndex(1)
        self.app.processEvents()
        before = left.grab().toImage()
        w.comparison.tabs.setCurrentIndex(0)
        self.app.processEvents()
        right_before = right.grab().toImage()
        view = right.window, right.trace_window
        w.open_context('filtre')
        w.filter_controls.set_draft(FilterRecipe(FieldFilter('lowpass', (30.,), order=4)))
        self.assertEqual(left.grab().toImage(), before)
        w.filter_controls.apply_button.click()
        self.app.processEvents()
        self.assertEqual(left.grab().toImage(), before)
        self.assertNotEqual(right.grab().toImage(), right_before)
        self.assertTrue(right.center_dc)
        self.assertEqual(right.field_filter.mode, 'lowpass')
        w.open_context('kazanc')
        controls = w.gain_controls
        for key in ('fixed', 'agc_rms', 'agc_mean_abs', 'legacy_trace'):
            controls.method_selector.setCurrentIndex(controls.method_selector.findData(key))
            if key == 'fixed':
                w.gain.setValue(2.)
            previous = right.grab().toImage()
            controls.apply_button.click()
            self.app.processEvents()
            self.assertEqual(w._applied_gain_method, key)
            self.assertEqual(left.grab().toImage(), before)
            self.assertNotEqual(right.grab().toImage(), previous)
            self.assertEqual(right.gain, 2. if key == 'fixed' else 1.)
            self.assertEqual(w.comparison.amplitude_mode, 'shared' if key == 'fixed' else 'independent')
            self.assertEqual((right.window, right.trace_window), view)
            self.assert_views_equal()
        self.assertTrue(right.per_trace)
        self.assertFalse(left.per_trace)
        snap = main_snapshot(w).metadata
        self.assertEqual(snap['comparison']['purpose'], 'raw_processed')
        self.assertEqual(snap['comparison']['amplitude_mode'], 'independent')
        self.assertTrue(snap['panels']['processed']['per_trace_p98'])
        w.comparison.tabs.setCurrentIndex(1)
        self.app.processEvents()
        raw_snap = main_snapshot(w).metadata
        self.assertFalse(raw_snap['panels']['raw']['center_dc'])
        self.assertEqual(raw_snap['panels']['raw']['fixed_factor'], 1.)
        w.move_record(1)
        self.wait_idle()
        self.assertEqual(w.selected.ffid, 2)
        self.assertEqual(w.comparison.active_tab, 'raw')
        self.assertTrue(left.isVisible())
        self.assertTrue(right.per_trace)
        self.assertIs(left.display_samples[0], right.preview.samples[0])
        self.assertFalse(left.center_dc or left.filter_active or left.gain_active)
        self.assert_views_equal()
        self.assertEqual([hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
                         [self.source_digests[p] for p in paths])
        action.trigger()
        self.assertFalse(w.comparison.enabled)
        self.assertTrue(right.per_trace)
        self.assertFalse(action.isChecked())

    def test_failed_interactive_gain_keeps_common_scale(self):
        self.add_records()
        w, wave = self.window, self.window.waveform
        w.open_processed_comparison()
        self.assertEqual(w.comparison.amplitude_mode, 'shared')
        before = wave.scale, wave.gain_parameters, wave.display_status['comparison_reference']
        with patch.object(wave, '_prepare_gain', side_effect=ValueError('Invalid gate')):
            self.assertFalse(w.apply_gain_settings(GainParameters(agc_mode='rms'), method='agc_rms'))
        self.assertEqual(w.comparison.amplitude_mode, 'shared')
        self.assertEqual(w.amplitude_mode.currentData(), 'shared')
        self.assertEqual((wave.scale, wave.gain_parameters, wave.display_status['comparison_reference']), before)

    def test_single_per_trace_caption_rejects_amplitude_comparison(self):
        self.add_records()
        self.window.settings_button.setChecked(True)
        self.window.compare_button.setChecked(False)
        self.assertTrue(self.window.apply_gain_settings(GainParameters(),method='legacy_trace'))
        self.app.processEvents()
        self.assertTrue(self.window.waveform.per_trace)
        caption=self.window.comparison.band_caption.text()
        self.assertIn('P98',caption)
        self.assertIn('genlik kıyaslanmaz',caption)
        self.assertNotIn('P98=',caption)
        self.assertNotIn('ORTAK',caption)
        self.assertIsNone(self.window.waveform.display_status['comparison_reference'])

    def test_single_unusable_amplitudes_have_waiting_reference_caption(self):
        paths=[self.root/f'shot{i}.sgd' for i in (1,2)]
        for index,(path,values) in enumerate(zip(paths,(np.zeros(1200),np.full(1200,np.nan))),1):
            path.write_bytes(record(ffid=index,channels=4,values=tuple(values),dt_us=1000))
        digests=[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        self.window.add_paths(paths)
        self.wait_idle()
        wave=self.window.waveform
        for ffid in (1,2):
            self.assertEqual(self.window.selected.ffid,ffid)
            self.assertFalse(self.window.comparison.enabled)
            self.assertFalse(wave.native_scale_usable)
            self.assertIsNone(wave.reference_scale)
            self.assertIsNone(wave.reference_source)
            self.assertIn('REF BEKLİYOR',self.window.comparison.band_caption.text())
            self.assertNotIn('P98=1',self.window.comparison.band_caption.text())
            self.assertTrue(all(not a.flags.writeable for a in wave.preview.samples))
            if ffid==1:
                self.window.shot_next.click()
                self.wait_idle()
        self.assertEqual(digests,[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths])

    def test_default_single_qc_uses_band_native_scale_and_main_clip(self):
        self.add_records(channels=48)
        window=self.window
        wave=window.waveform
        self.assertFalse(window.compare_button.isChecked())
        self.assertFalse(window.comparison.enabled)
        self.assertFalse(window.raw_waveform.isVisible())
        self.assertTrue(wave.isVisible())
        self.select_control_toolbar(window.comparison_toolbar)
        self.assertTrue(window.comparison_toolbar.isVisible())
        self.assertTrue(window.amplitude_mode.isVisible())
        self.assertFalse(window.amplitude_mode.isEnabled())
        self.assertTrue(window.comparison_toolbar.isAncestorOf(window.compare_button))
        self.assertTrue(window.compare_button.isVisible())
        self.select_control_toolbar(window.gain_toolbar)
        self.assertTrue(window.gain_toolbar.isAncestorOf(window.clip_spin))
        # Reference/clip options now live in an explicit disclosure card.
        window.gain_controls.reference_group.setChecked(True)
        self.app.processEvents()
        self.assertTrue(window.clip_spin.isVisible())
        self.assertEqual(window.clip_spin.minimum(),.1)
        self.assertEqual(window.clip_spin.maximum(),10.)
        self.assertEqual(window.clip_spin.value(),1.5)
        self.assertTrue(wave.band_enabled)
        self.assertEqual(wave.scale,wave.native_scale)
        self.assertIsNone(wave.display_status['comparison_reference'])
        self.assertGreater(window.raw_waveform.native_scale,wave.scale*5)
        self.assertIsNone(window.single_trace_pitch.currentData())
        self.assertEqual(wave.width(), window.comparison.width())
        self.assertFalse(window.comparison.report()['enabled'])
        self.assert_readonly_pair()

    def test_single_raw_band_toggle_keeps_preview_window_and_original_samples(self):
        paths=self.add_records()
        wave=self.window.waveform
        wave.set_view((.4,1.05),(1.25,10.25))
        preview=wave.preview
        view,trace_view=wave.window,wave.trace_window
        raw=[a.copy() for a in preview.samples]
        filtered=[a.copy() for a in wave.display_samples]
        band_scale=wave.native_scale
        self.assertTrue(self.window.apply_filter_recipe(FilterRecipe()))
        self.app.processEvents()
        self.assertIs(wave.preview,preview)
        self.assertFalse(wave.band_enabled)
        self.assertEqual(wave.window,view)
        self.assertEqual(wave.trace_window,trace_view)
        for actual,expected in zip(wave.display_samples,raw):
            np.testing.assert_array_equal(actual,expected)
        self.assertTrue(self.window.apply_filter_recipe(FilterRecipe(FieldFilter('cosine', (10., 15., 180., 240.)))))
        self.app.processEvents()
        self.assertIs(wave.preview,preview)
        self.assertEqual(wave.scale,band_scale)
        self.assertEqual(wave.window,view)
        self.assertEqual(wave.trace_window,trace_view)
        for actual,expected in zip(wave.display_samples,filtered):
            np.testing.assert_array_equal(actual,expected)
        self.window.set_display_preset('raw')
        self.app.processEvents()
        self.assertFalse(wave.band_enabled)
        self.assertTrue(wave.center_dc)
        self.assertEqual(wave.window,view)
        self.assertEqual(wave.trace_window,trace_view)
        self.assertIsNone(wave.display_status['comparison_reference'])
        for actual,expected in zip(wave.preview.samples,raw):
            np.testing.assert_array_equal(actual,expected)
            self.assertFalse(actual.flags.writeable)
        self.assertEqual(self.source_digests[paths[0]],hashlib.sha256(paths[0].read_bytes()).hexdigest())

    def test_single_clip_and_gain_change_only_display_coordinates(self):
        paths=self.add_records()
        wave=self.window.waveform
        wave.set_view((.4,1.05),(1.,10.))
        preview,scale=wave.preview,wave.native_scale
        window,trace_window=wave.window,wave.trace_window
        display_arrays=list(wave.display_samples)
        with patch('segd_imager.ui.waveform.bandpass_display',
                   side_effect=AssertionError('Display clip/gain must not rerun band DSP')) as transform:
            self.window.clip_spin.setValue(.6)
            self.apply_fixed_gain(1.75)
            self.app.processEvents()
            transform.assert_not_called()
        self.assertEqual(wave.clip,.6)
        self.assertEqual(wave.gain,1.75)
        self.assertEqual(wave.native_scale,scale)
        self.assertEqual(wave.scale,scale)
        self.assertEqual(wave.window,window)
        self.assertEqual(wave.trace_window,trace_window)
        self.assertIs(wave.preview,preview)
        for actual,expected in zip(wave.display_samples,display_arrays):
            self.assertIs(actual,expected)
        self.assertEqual(self.source_digests[paths[0]],hashlib.sha256(paths[0].read_bytes()).hexdigest())

    def test_optional_pair_can_be_opened_and_closed_from_inspection_toolbar(self):
        self.add_records()
        window=self.window
        wave=window.waveform
        wave.set_view((.4,1.05),(1.,10.))
        preview,native=wave.preview,wave.native_scale
        data_window,trace_window=wave.window,wave.trace_window
        window.settings_button.setChecked(True)
        self.select_control_toolbar(window.comparison_toolbar)
        self.app.processEvents()
        self.assertTrue(window.compare_button.isVisible())
        window.compare_button.click()
        self.app.processEvents()
        self.assertTrue(window.comparison.enabled)
        self.assertFalse(window.single_trace_pitch.isEnabled())
        self.assertFalse(window.comparison_toolbar.isVisible())
        self.assertTrue(window.isFullScreen())
        self.assertTrue(window.amplitude_mode.isEnabled())
        self.assertFalse(window.raw_waveform.isVisible())
        self.assertEqual(wave.scale,window.raw_waveform.native_scale)
        self.select_control_toolbar(window.comparison_toolbar)
        window.compare_button.click()
        self.app.processEvents()
        self.assertFalse(window.comparison.enabled)
        self.assertFalse(window.isFullScreen())
        self.assertTrue(window.single_trace_pitch.isEnabled())
        self.assertTrue(window.comparison_toolbar.isVisible())
        self.assertFalse(window.amplitude_mode.isEnabled())
        self.assertFalse(window.raw_waveform.isVisible())
        self.assertIs(wave.preview,preview)
        self.assertEqual(wave.scale,native)
        self.assertEqual(wave.window,data_window)
        self.assertEqual(wave.trace_window,trace_window)
        self.assertIsNone(wave.display_status['comparison_reference'])

    def test_explicit_compact_trace_pitch_and_floating_list_preserve_view(self):
        self.add_records(channels=48)
        window=self.window
        wave=window.waveform
        window.single_trace_pitch.setCurrentIndex(window.single_trace_pitch.findData(12.))
        self.app.processEvents()
        wave.set_view((.4,1.05),(0.,48.))
        view,trace_view=wave.window,wave.trace_window
        self.assertAlmostEqual(wave.plot_rect().width()/48,12.,delta=1/48)
        window.resize(1800,950)
        self.app.processEvents()
        self.assertAlmostEqual(wave.plot_rect().width()/48,12.,delta=1/48)
        self.assertLess(window.comparison.stack.width(),window.comparison.width())
        # A floating navigator takes no width from the compact shot view.
        window.list_button.setChecked(True)
        window.resize(800,768)
        self.app.processEvents()
        self.assertTrue(window.navigator.isVisible())
        self.assertAlmostEqual(wave.plot_rect().width()/48,12.,delta=1/48)
        self.assertLessEqual(window.comparison.stack.width(),window.comparison.width())
        self.assertEqual(wave.window,view)
        self.assertEqual(wave.trace_window,trace_view)
        window.resize(1366,768)
        self.app.processEvents()
        self.assertAlmostEqual(wave.plot_rect().width()/48,12.,delta=1/48)

    def test_horizontal_zoom_magnifies_traces_without_shrinking_fixed_frame(self):
        self.add_records(channels=48)
        wave=self.window.waveform
        wave.set_view((.4,1.05),(0.,48.))
        canvas_width=wave.width()
        initial_pitch=wave.plot_rect().width()/48
        wave.zoom(.5,horizontal=True)
        self.app.processEvents()
        self.assertEqual(wave.width(),canvas_width)
        np.testing.assert_allclose(wave.trace_window,(12.,36.))
        self.assertAlmostEqual(wave.plot_rect().width()/24,initial_pitch*2)
        np.testing.assert_allclose(wave.window,(.4,1.05))

    def test_fill_trace_pitch_uses_available_width_without_altering_data_view(self):
        self.add_records(channels=48)
        window=self.window
        wave=window.waveform
        window.single_trace_pitch.setCurrentIndex(window.single_trace_pitch.findData(12.))
        self.app.processEvents()
        wave.set_view((.4,1.05),(0.,48.))
        view,trace_view=wave.window,wave.trace_window
        initial_width=wave.width()
        fill_index=window.single_trace_pitch.findData(None)
        self.assertGreaterEqual(fill_index,0)
        window.single_trace_pitch.setCurrentIndex(fill_index)
        self.app.processEvents()
        self.assertGreater(wave.width(),initial_width)
        self.assertAlmostEqual(wave.width(),window.comparison.width(),delta=2)
        self.assertIsNone(window.comparison.report()['single_trace_pitch_requested'])
        self.assertEqual(wave.window,view)
        self.assertEqual(wave.trace_window,trace_view)


if __name__=='__main__':
    unittest.main()
