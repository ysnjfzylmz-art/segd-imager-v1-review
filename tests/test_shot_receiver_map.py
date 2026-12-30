"""Atış QC uses the verified active receiver scope in its shared report."""
from collections import Counter
import re
from unittest.mock import patch

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QTextDocument
from PySide6.QtTest import QTest

from segd_imager.io.segd.reader import inspect_file
from segd_imager.qc.sensor_qc import TestMeasurements as SensorMeasurements
from segd_imager.ui.sensorqcratios import report_document
from tests.test_comparison_ui import MainViewFixtureCase
from tests.test_fk_geometry import positioned_record


class ShotReceiverMapTests(MainViewFixtureCase):
    def add_positioned_shot(self):
        path = self.root / 'shot-map.segd'
        raw = bytearray(positioned_record(revision='3.0', position_type=1))
        path.write_bytes(raw)
        trace = inspect_file(path).records[0].traces[0]
        size = trace.nsamples * 4
        raw[trace.data_offset:trace.data_offset + size] = bytes(size)
        path.write_bytes(raw)
        self.window.add_paths([path])
        self.wait_idle()
        self.window.open_context('sensorqc')
        self.wait_idle()
        return self.window.sensor_qc

    def test_shot_map_and_pdf_use_active_seismic_traces_instead_of_table_filter(self):
        panel = self.add_positioned_shot()
        self.assertEqual(panel.dead_reasons, {1: 'zero_filled'})
        panel.show_ratios()
        report = panel.ratio_window.report
        expected = report['receiver_map']
        self.assertTrue(expected['complete'])
        self.assertEqual(expected['active_observations'], 31)
        self.assertEqual(expected['located_observations'], 31)
        self.assertIn('planlanan', panel.ratio_window.body.toPlainText().casefold())

        panel.filter.setCurrentIndex(panel.filter.findData('dead'))
        self.assertEqual(panel.model.rowCount(), 1)
        self.assertEqual(panel.ratio_window.report['receiver_map'], expected)

        pdf = self.root / 'active-receivers.pdf'
        with patch('segd_imager.ui.sensorqcratios.choose_pdf_file', return_value=pdf):
            panel.ratio_window.save_pdf()
        contents = pdf.read_bytes()
        self.assertTrue(contents.startswith(b'%PDF-'))
        # At least two embedded figures: the existing ratio chart and the active receiver map.
        self.assertGreaterEqual(len(re.findall(rb'/Subtype\s*/Image', contents)), 2)

    def test_shot_map_waits_for_complete_sample_verification(self):
        panel = self.add_positioned_shot()
        panel.show_ratios()
        offsets, checked, expected = panel.signal_evidence
        self.assertEqual(checked, expected)
        panel.signal_evidence = offsets, checked - 1, expected
        panel.refresh()
        report = panel.ratio_window.report['receiver_map']
        self.assertFalse(report['complete'])
        self.assertEqual(report['active_observations'], 0)
        self.assertEqual(report['layers'], [])
        panel.signal_evidence = offsets, checked, expected
        panel.signal_error = 'Sample verification error'
        panel.refresh()
        self.assertEqual(panel.ratio_window.report['receiver_map'], report)

    def test_selected_sensor_colors_existing_map_and_is_preserved_in_pdf(self):
        panel = self.add_positioned_shot()
        panel.measurements = SensorMeasurements(
            {2: {'tilt_deg': 5.}, 3: {'tilt_deg': 15.}}, '', 'Color test', {},
            '0' * 64, 'tilt.csv')
        lower, upper = panel.inputs['tilt_deg']
        lower.setText('-10')
        upper.setText('10')
        panel.refresh()
        panel.show_ratios()
        ratios = panel.ratio_window
        report = ratios.report
        choice = ratios.map_criterion.findData('tilt_deg')
        self.assertGreaterEqual(choice, 0)
        layer, = report['receiver_map']['layers']
        self.assertEqual(Counter(layer['outcomes']['tilt_deg']), {'pass': 1, 'fail': 1, 'unknown': 29})
        url = QUrl('qc:/receiver-map/0')
        before = ratios.body.document().resource(QTextDocument.ResourceType.ImageResource, url)

        with patch('segd_imager.ui.sensorqc.receiver_map_data') as rebuild:
            ratios.map_criterion.setCurrentIndex(choice)
        rebuild.assert_not_called()
        self.assertIs(ratios.report, report)
        after = ratios.body.document().resource(QTextDocument.ResourceType.ImageResource, url)
        self.assertNotEqual(before, after)

        upper.setText('4')
        panel.refresh()
        self.assertEqual(ratios.map_criterion.currentData(), 'tilt_deg')
        new_layer, = ratios.report['receiver_map']['layers']
        self.assertEqual(Counter(new_layer['outcomes']['tilt_deg']), {'fail': 2, 'unknown': 29})

        pdf = self.root / 'colored-receivers.pdf'
        with (patch('segd_imager.ui.sensorqcratios.choose_pdf_file', return_value=pdf),
              patch('segd_imager.ui.sensorqcratios.report_document',
                    wraps=report_document) as render):
            ratios.save_pdf()
        self.assertEqual(render.call_args.kwargs['map_criterion'], 'tilt_deg')
        self.assertTrue(pdf.read_bytes().startswith(b'%PDF-'))

    def test_fullscreen_widens_the_map_and_escape_restores_the_report(self):
        panel = self.add_positioned_shot()
        panel.show_ratios()
        ratios = panel.ratio_window
        ratios.resize(660, 570)
        QTest.qWait(150)
        index = ratios.map_criterion.findData('tilt_deg')
        self.assertGreaterEqual(index, 0)
        ratios.map_criterion.setCurrentIndex(index)
        report = ratios.report
        geometry = ratios.geometry()
        self.assertLess(ratios.fullscreen_button.x(), ratios.close_button.x())

        def map_width():
            resource = ratios.body.document().resource(QTextDocument.ResourceType.ImageResource,
                                                       QUrl('qc:/receiver-map/0'))
            return resource.width()

        normal_width = map_width()
        self.assertGreater(ratios.body.verticalScrollBar().value(), 0)
        with patch('segd_imager.ui.sensorqc.receiver_map_data') as rebuild:
            ratios.fullscreen_button.click()
            QTest.qWait(150)
            self.assertTrue(ratios.isFullScreen())
            self.assertEqual(ratios.fullscreen_button.text(), 'Pencereye dön')
            self.assertGreater(map_width(), normal_width)
            self.assertGreater(ratios.body.verticalScrollBar().value(), 0)
            QTest.keyClick(ratios.body, Qt.Key.Key_Escape)
            QTest.qWait(150)
        rebuild.assert_not_called()
        self.assertTrue(ratios.isVisible())
        self.assertFalse(ratios.isFullScreen())
        self.assertEqual(ratios.geometry(), geometry)
        self.assertEqual(map_width(), normal_width)
        self.assertIs(ratios.report, report)
        self.assertEqual(ratios.map_criterion.currentData(), 'tilt_deg')
        ratios.fullscreen_button.click()
        ratios.close_button.click()
        self.assertFalse(ratios.isVisible())
