from fractions import Fraction
import struct
from unittest.mock import patch

from PySide6.QtTest import QTest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent

from tests.fixture_factory import record, sensor_qc_record
from tests.test_comparison_ui import MainViewFixtureCase
from tests.test_sensor_qc import write_measurements


def wired_record(ffid, *, leakage_at_third=.5e6, missing_tilt_at=()):
    original = record('3.0', ffid=ffid, channels=4)
    head = bytearray(original[:192])
    head[16] = 0x13
    head[123] = 4
    body = bytearray()
    stamp = (123_456_789).to_bytes(8, 'big', signed=True)
    for index, (resistance, leakage, tilt) in enumerate(
            ((1000., 3e6, 0.), (800., 0., 16.), (1000., leakage_at_third, 0.), (1100., 4e6, 0.))):
        start = 192 + index * 76
        trace = bytearray(original[start:start + 52])
        trace[9] = 4
        body.extend(trace)
        if index + 1 in missing_tilt_at:
            tilt = float('nan')
        for args in ((resistance, 1250., 900., 1045, 2100, 0x3000),
                     (leakage, 5e6, 1e6, 1045, 2100, 0x3003),
                     (tilt, 10., -10., 1033, 2001, 0x3001)):
            body.extend(stamp + struct.pack('>fffHHH', *args) + bytes(5) + b'\x61')
        body.extend(original[start + 52:start + 76] if index else bytes(24))
    head[72:88] = (len(head) + len(body)).to_bytes(8, 'big') * 2
    return bytes(head + body)


class SensorQCUITests(MainViewFixtureCase):
    def test_ratio_window_updates_and_saves_the_same_shot_report(self):
        first = self.root/'01_sensor.segd'
        second = self.root/'02_other.segd'
        first.write_bytes(sensor_qc_record('3.1'))
        second.write_bytes(record('3.1', ffid=2))
        window = self.window
        window.add_paths([first, second])
        self.wait_idle()
        wave = window.waveform
        size = wave.size()
        window.open_context('sensorqc')
        self.wait_idle()
        panel = window.sensor_qc
        panel.inputs['leakage_mohm'][0].setText('2')
        panel.ratio_button.click()
        ratios = panel.ratio_window
        self.assertTrue(ratios.isVisible())
        self.assertFalse(ratios.isModal())
        self.assertEqual(wave.size(), size)
        self.assertEqual(ratios.report['eligible_traces'], 5)
        self.assertEqual(ratios.report['metric_counts']['leakage_mohm'], {'fail': 1, 'unknown': 4})
        self.assertIn('1 (%20,00)', ratios.body.toPlainText())
        self.assertIn('4 (%80,00)', ratios.body.toPlainText())
        panel.inputs['leakage_mohm'][0].setText('1')
        panel.refresh()
        self.assertEqual(ratios.report['metric_counts']['leakage_mohm'], {'pass': 1, 'unknown': 4})
        self.assertEqual(ratios.report['limits']['leakage_mohm'], (1., None))
        path = self.root/'sensör oranları.pdf'
        with patch('segd_imager.ui.sensorqcratios.QFileDialog') as file_dialog:
            chooser = file_dialog.return_value
            chooser.exec.return_value = 1
            chooser.selectedFiles.return_value = [str(path)]
            ratios.save_button.click()
            chooser.setDefaultSuffix.assert_called_once_with('pdf')
        pdf = path.read_bytes()
        self.assertTrue(pdf.startswith(b'%PDF-'))
        self.assertTrue(pdf.rstrip().endswith(b'%%EOF'))
        self.assertIn('Kaydedildi', ratios.feedback.text())
        panel.close()
        self.assertTrue(ratios.isVisible())
        window.move_record(1)
        self.wait_idle()
        self.assertEqual(ratios.report['ffid'], 2)
        self.assertIn('FFID 2', ratios.body.toPlainText())
        self.assertNotIn('FFID 1', ratios.body.toPlainText())
        ratios.close()

    def test_shot_qc_combination_counts_joint_results_on_eligible_traces(self):
        path = self.root/'701.segd'
        path.write_bytes(wired_record(701, missing_tilt_at=(4,)))
        self.window.add_paths([path])
        self.wait_idle()
        self.window.open_context('sensorqc')
        self.wait_idle()
        panel = self.window.sensor_qc
        panel.ratio_button.click()
        ratios = panel.ratio_window

        def result(passed, failed, common_fail, missing):
            return dict(eligible=3, configured=True, common_fail=common_fail,
                        **{'pass': passed, 'fail': failed, 'unknown': missing})

        expected = {'tilt_resistance': result(1, 1, 1, 1),
                    'tilt_leakage': result(0, 2, 1, 1),
                    'leakage_resistance': result(1, 2, 1, 0),
                    'tilt_leakage_resistance': result(0, 2, 1, 1)}
        self.assertTrue(ratios.report['combination_profile_supported'])
        self.assertEqual(ratios.report['combinations'], expected)
        self.assertEqual(ratios.report['dead_channels'], {'zero_filled': 1})
        text = ratios.body.toPlainText()
        self.assertIn('Tilt & Resistance', text)
        self.assertIn('Tilt & Leakage & Resistance', text)
        self.assertIn('Ortak hata', text)
        self.assertIn('Üçlü hata ilgili üç ikili sayımda da yer alır.', text)
        self.assertIn('1 (%33,33)', text)
        panel.filter.setCurrentIndex(panel.filter.findData('dead'))
        self.assertEqual(panel.model.rowCount(), 1)
        self.assertEqual(ratios.report['combinations'], expected)

        pdf = self.root/'kombinasyon-701.pdf'
        with patch('segd_imager.ui.sensorqcratios.choose_pdf_file', return_value=pdf):
            ratios.save_button.click()
        self.assertTrue(pdf.read_bytes().startswith(b'%PDF-'))

        for field in panel.inputs['tilt_pct']:
            field.clear()
        panel.refresh()
        self.assertFalse(ratios.report['combinations']['tilt_resistance']['configured'])
        self.assertEqual(ratios.report['combinations']['leakage_resistance'], result(1, 2, 1, 0))
        self.assertIn('Ölçüm sınırı gerekli', ratios.body.toPlainText())

    def test_hover_follows_trace_and_hides_on_leave_and_view_change(self):
        path = self.root/'trace_hover.segd'
        raw = bytearray(sensor_qc_record('3.1'))
        raw[215:218] = (1001).to_bytes(3, 'big')
        path.write_bytes(raw)
        window = self.window
        window.add_paths([path])
        self.wait_idle()
        wave = window.waveform
        card = wave._trace_hover_label
        plot = wave.plot_rect()

        def move(ordinal):
            point = QPointF(plot.left()+plot.width()*(ordinal-.5)/5, plot.center().y())
            event = QMouseEvent(QEvent.Type.MouseMove, point, wave.mapToGlobal(point),
                                Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
            self.app.sendEvent(wave, event)

        move(1)
        self.assertTrue(card.isVisible())
        self.assertIn('İstasyon 1001', card.text())
        self.assertIn('450 Ω', card.text())
        move(2)
        self.assertIn('1.5 MΩ', card.text())
        self.assertNotIn(' mV', card.text())
        move(3)
        self.assertIn('-7.5 %', card.text())
        move(4)
        self.assertIn('+7.162', card.text())
        self.app.sendEvent(wave, QEvent(QEvent.Type.Leave))
        self.assertFalse(card.isVisible())
        move(1)
        wave.set_view(trace_window=(1., 4.))
        self.assertFalse(card.isVisible())
        wave.reset_view()
        window.open_context('sensorqc')
        panel = window.sensor_qc
        source = self.root/'measurements.csv'
        write_measurements(source, window.selected.uid, [dict(trace_index=3, leakage_mv=.6,
                           noise_db=-64, noise_db_reference='1 V RMS', tilt_pct=-2)])
        panel.import_csv(source)
        self.wait_idle()
        panel.close()
        move(3)
        self.assertTrue(card.isVisible())
        self.assertIn('0.6 mV', card.text())
        self.assertIn('-64 dB (ref. 1 V RMS)', card.text())
        self.assertIn('-2 %', card.text())
        panel.clear_measurements()
        self.assertFalse(card.isVisible())
        self.assertEqual(path.read_bytes(), raw)

    def test_channel_header_live_threshold_counts_and_record_reset(self):
        first = self.root/'01_sensor.segd'
        second = self.root/'02_other.segd'
        raw = sensor_qc_record('3.1')
        first.write_bytes(raw)
        second.write_bytes(record('3.1', ffid=2))
        window = self.window
        window.add_paths([first, second])
        self.wait_idle()
        wave = window.waveform
        base = wave.preview, wave.size(), wave.trace_window
        window.open_context('sensorqc')
        panel = window.sensor_qc
        self.assertTrue(panel.isVisible())
        self.assertEqual(panel.model.rowCount(), 5)
        self.assertEqual(panel.recorder_counts['ambiguous'], 1)
        panel.table.selectRow(0)
        self.assertIn('THE 2 · 0x41', panel.header.toPlainText())
        self.assertIn('SYNTH-1', panel.header.toPlainText())
        self.assertIn('Resistance 450 Ω', panel.header.toPlainText())
        panel.inputs['leakage_mohm'][0].setText('2')
        QTest.qWait(230)
        self.assertEqual(panel.counts, {'fail':1, 'unknown':4})
        tests = self.root/'tests.csv'
        write_measurements(tests, window.selected.uid, [dict(trace_index=1, tilt_deg=2, resistance_ohm=450,
            leakage_mohm=8, noise_rms=4, noise_unit='uV_rms'), dict(trace_index=2, leakage_mohm=2)])
        panel.import_csv(tests)
        self.wait_idle()
        panel.inputs['tilt_deg'][1].setText('5')
        panel.inputs['resistance_ohm'][0].setText('400')
        panel.inputs['resistance_ohm'][1].setText('600')
        panel.inputs['leakage_mohm'][0].setText('5')
        panel.inputs['noise_rms'][1].setText('10')
        QTest.qWait(230)
        self.assertEqual(panel.counts, {'pass':1, 'fail':1, 'unknown':3})
        self.assertIn('1/5 (%20.0)', panel.summary.text())
        panel.filter.setCurrentIndex(panel.filter.findData('fail'))
        self.assertEqual(panel.model.rowCount(), 1)
        self.assertEqual(panel.model.rows[0][0], 2)
        self.assertEqual(panel.counts['unknown'], 3)
        self.assertIs(wave.preview, base[0])
        self.assertEqual((wave.size(), wave.trace_window), base[1:])
        self.assertEqual(first.read_bytes(), raw)
        window.move_record(1)
        self.wait_idle()
        self.assertIsNone(panel.measurements)
        self.assertEqual(panel.rules, {})

    def test_wired_tab_excludes_only_evidenced_dead_channels_and_keeps_limits(self):
        paths = [self.root/'701.segd', self.root/'702.segd']
        for path in paths:
            path.write_bytes(wired_record(int(path.stem)))
        generic = self.root/'999.segd'
        generic.write_bytes(record('3.1', ffid=999, channels=4))
        window = self.window
        window.add_paths([*paths, generic])
        self.wait_idle()
        wave = window.waveform
        size, preview = wave.size(), wave.preview
        window.context_menu_actions['sensorqc'].trigger()
        self.wait_idle()
        panel = window.sensor_qc
        self.assertTrue(panel.isVisible())
        self.assertFalse(window.context_sidebar.isVisible())
        self.assertEqual((wave.size(), wave.preview), (size, preview))
        self.assertEqual(panel.model.metric_keys, ('noise_rms', 'leakage_mohm', 'tilt_pct', 'resistance_ohm'))
        self.assertEqual(panel.dead_reasons, {1: 'zero_filled'})
        self.assertEqual(panel.report()['limits'], {'leakage_mohm': (1., 5.), 'tilt_pct': (-10., 10.),
                                                   'resistance_ohm': (900., 1250.)})
        self.assertEqual(tuple(field.text() for field in panel.inputs['noise_rms']), ('', ''))
        self.assertEqual(panel.metric_counts['noise_rms'], {'unknown': 3})
        source = self.root/'noise.csv'
        write_measurements(source, window.selected.uid, [dict(trace_index=2, noise_rms=6., noise_unit='uV_rms',
                           leakage_mohm=4.), dict(trace_index=4, noise_rms=1., noise_unit='uV_rms')])
        panel.import_csv(source)
        self.wait_idle()
        panel.inputs['noise_rms'][1].setText('3')
        panel.inputs['leakage_mohm'][0].setText('1,25')
        panel.inputs['tilt_pct'][1].setText('9')
        panel.inputs['resistance_ohm'][1].clear()
        panel.refresh()
        self.assertEqual(panel.dead_reasons, {1: 'zero_filled', 2: 'four_metrics'})
        self.assertEqual(panel.metric_counts['leakage_mohm'], {'pass': 1, 'fail': 1})
        self.assertEqual(panel.metric_counts['noise_rms'], {'pass': 1, 'unknown': 1})
        self.assertEqual(panel.report()['eligible_traces'], 2)
        panel.filter.setCurrentIndex(panel.filter.findData('dead'))
        self.assertEqual(panel.model.rowCount(), 2)
        panel.table.selectRow(1)
        self.assertIn('Dört ölçümün her biri', panel.header.toPlainText())
        self.assertIs(wave.preview, preview)
        self.assertEqual(paths[0].read_bytes(), wired_record(701))
        window.move_record(1)
        self.wait_idle()
        expected = {'leakage_mohm': (1.25, 5.), 'tilt_pct': (-10., 9.), 'resistance_ohm': (900., None)}
        self.assertEqual(panel.report()['limits'], expected)
        self.assertEqual(tuple(field.text() for field in panel.inputs['noise_rms']), ('', ''))
        self.assertEqual(panel.dead_reasons, {1: 'zero_filled'})
        window.move_record(1)
        self.wait_idle()
        self.assertFalse(panel.wired)
        self.assertEqual(panel.report()['limits'], {})
        panel.inputs['resistance_ohm'][1].setText('600')
        window.move_record(-1)
        self.wait_idle()
        self.assertTrue(panel.wired)
        self.assertEqual(panel.report()['limits'], expected)
        self.assertEqual(panel.inputs['leakage_mohm'][0].text(), '1,25')
        self.assertEqual(panel.inputs['resistance_ohm'][1].text(), '')

    def test_daily_noise_zero_and_unit_bound_follow_source_not_selected_ffid(self):
        paths = [self.root / f'{ffid}.segd' for ffid in (701, 702)]
        for path in paths:
            path.write_bytes(wired_record(int(path.stem)))
        window = self.window
        window.add_paths(paths)
        self.wait_idle()
        window.open_context('sensorqc')
        self.wait_idle()
        panel = window.sensor_qc
        source = self.root / 'noise.csv'
        write_measurements(source, window.selected.uid, [
            dict(trace_index=2, noise_rms=0., noise_unit='uV_rms')])
        panel.import_csv(source)
        self.wait_idle()
        window.move_record(1)
        self.wait_idle()
        panel.daily_button.click()
        daily = panel.daily_window
        daily.targets['tilt_pct'].setText('80')
        daily.run_button.click()
        self.wait_idle()
        self.assertEqual([row['eligible'] for row in daily.report['shots']], [2, 3])
        self.assertEqual(daily.report['metrics']['tilt_pct']['average'], (Fraction(250, 3),) * 2)
        self.assertEqual(daily.report['daily_status'], 'pass')
        self.assertIn('CSV bağlı atış 1/2', daily.body.toPlainText())
        window.move_record(-1)
        self.wait_idle()
        self.assertTrue(daily.report_is_current())
        write_measurements(source, window.selected.uid, [
            dict(trace_index=2, noise_rms=6., noise_unit='uV_rms')])
        panel.import_csv(source)
        self.wait_idle()
        panel.inputs['noise_rms'][1].setText('3,5')
        window.move_record(1)
        self.wait_idle()
        self.assertFalse(panel.inputs['noise_rms'][1].text())
        daily.run_button.click()
        self.wait_idle()
        self.assertEqual(daily.report['rules']['noise_rms'], (None, 3.5))
        self.assertEqual(daily.report['daily_status'], 'pass')
        window.move_record(-1)
        self.wait_idle()
        self.assertEqual(panel.inputs['noise_rms'][1].text(), '3,5')
        panel.inputs['noise_rms'][1].clear()
        self.assertFalse(daily.report_is_current())
        daily.run_button.click()
        self.wait_idle()
        self.assertNotIn('noise_rms', daily.report['rules'])
        self.assertEqual(daily.report['daily_status'], 'fail')
        panel.inputs['noise_rms'][1].setText('3,5')
        panel.clear_measurements()
        panel.import_csv(source)
        self.wait_idle()
        daily.run_button.click()
        self.wait_idle()
        self.assertNotIn('noise_rms', daily.report['rules'])

    def test_daily_mixed_noise_units_only_use_explicit_zero_evidence(self):
        paths = [self.root / f'{ffid}.segd' for ffid in (701, 702)]
        for path in paths:
            path.write_bytes(wired_record(int(path.stem)))
        window = self.window
        window.add_paths(paths)
        self.wait_idle()
        window.open_context('sensorqc')
        self.wait_idle()
        panel = window.sensor_qc
        for index, (unit, value) in enumerate((('uV_rms', 6.), ('ug_rms', 0.))):
            if index:
                window.move_record(1)
                self.wait_idle()
            source = self.root / f'noise{index}.csv'
            write_measurements(source, window.selected.uid, [
                dict(trace_index=2, noise_rms=value, noise_unit=unit)])
            panel.import_csv(source)
            self.wait_idle()
            panel.inputs['noise_rms'][1].setText('3')
        panel.daily_button.click()
        daily = panel.daily_window
        daily.run_button.click()
        self.wait_idle()
        self.assertNotIn('noise_rms', daily.report['rules'])
        self.assertEqual([row['eligible'] for row in daily.report['shots']], [3, 2])
        self.assertIn('Farklı birimler', daily.body.toPlainText())
        self.assertIn('uV_rms', daily.body.toPlainText())
        self.assertIn('ug_rms', daily.body.toPlainText())
        window.move_record(-1)
        self.wait_idle()
        self.assertTrue(daily.report_is_current())
        panel.clear_measurements()
        self.assertFalse(daily.report_is_current())
        daily.run_button.click()
        self.wait_idle()
        self.assertEqual(daily.report['rules']['noise_rms'], (None, 3.))
        self.assertNotIn('Farklı birimler', daily.body.toPlainText())

    def test_daily_qc_averages_shot_success_and_reports_worst_shot(self):
        wired = [self.root/'701.segd', self.root/'702.segd']
        wired[0].write_bytes(wired_record(701))
        wired[1].write_bytes(wired_record(702, leakage_at_third=3e6))
        window = self.window
        window.add_paths(wired)
        self.wait_idle()
        window.open_context('sensorqc')
        self.wait_idle()
        panel = window.sensor_qc
        panel.daily_button.click()
        daily = panel.daily_window
        self.assertEqual({key: tuple(field.text() for field in fields)
                          for key, fields in daily.measurement_limits.items()},
                         {'leakage_mohm': ('1', '5'), 'resistance_ohm': ('900', '1250'), 'tilt_pct': ('-10', '10')})
        self.assertTrue(all(not field.text() for field in daily.targets.values()))
        daily.targets['leakage_mohm'].setText('50')
        daily.targets['resistance_ohm'].setText('60')
        daily.targets['tilt_pct'].setText('70')
        daily.run_button.click()
        self.wait_idle()

        report = daily.report
        self.assertIsNotNone(report, daily.feedback.text())
        self.assertEqual(report['rules'], {'leakage_mohm': (1., 5.), 'resistance_ohm': (900., 1250.),
                                           'tilt_pct': (-10., 10.)})
        self.assertEqual([shot['ffid'] for shot in report['shots']], [701, 702])
        self.assertEqual([shot['eligible'] for shot in report['shots']], [3, 3])
        self.assertEqual([shot['success']['leakage_mohm'][0] for shot in report['shots']],
                         [Fraction(100, 3), Fraction(200, 3)])
        self.assertEqual(report['metrics']['leakage_mohm']['average'], (50, 50))
        self.assertEqual([metric['status'] for metric in report['metrics'].values()], ['pass', 'pass', 'fail'])
        self.assertEqual(report['daily_status'], 'fail')
        self.assertEqual([shot['ffid'] for shot in report['worst']], [701])
        self.assertIn('701 · 701.segd', daily.body.toPlainText())
        self.assertIn('%50,00', daily.body.toPlainText())
        self.assertTrue(daily.save_button.isEnabled())

        export = self.root/'daily.pdf'
        with patch('segd_imager.ui.dailysensorqc.choose_pdf_file', return_value=export):
            daily.save_button.click()
        self.assertTrue(export.read_bytes().startswith(b'%PDF-'))

        daily.targets['tilt_pct'].setText('60')
        self.assertIn('önceki değerlendirme', daily.feedback.text())
        self.assertEqual(daily.report['targets']['tilt_pct'], 70)
        self.assertFalse(daily.save_button.isEnabled())
        with patch('segd_imager.ui.dailysensorqc.choose_pdf_file') as chooser:
            daily.save_pdf()
        chooser.assert_not_called()
        daily.run_button.click()
        self.wait_idle()
        self.assertEqual(daily.report['daily_status'], 'pass')
        self.assertTrue(daily.save_button.isEnabled())

        stale_export = self.root/'stale.pdf'

        def change_limit_while_choosing(*_):
            daily.measurement_limits['tilt_pct'][1].setText('9')
            return stale_export

        with patch('segd_imager.ui.dailysensorqc.choose_pdf_file', side_effect=change_limit_while_choosing):
            daily.save_button.click()
        self.assertFalse(daily.save_button.isEnabled())
        self.assertFalse(stale_export.exists())
        daily.measurement_limits['tilt_pct'][1].setText('10')

        unverified = self.root/'703.segd'
        unverified.write_bytes(record('3.0', ffid=703))
        window.add_paths([unverified])
        self.wait_idle()
        self.assertIn('önceki değerlendirme', daily.feedback.text())
        daily.run_button.click()
        self.wait_idle()
        self.assertEqual(daily.report['daily_status'], 'unknown')
        self.assertEqual(daily.report['metrics']['leakage_mohm']['average'],
                         (Fraction(100, 3), Fraction(200, 3)))
        self.assertEqual(daily.report['comparable'], 2)
        self.assertIn('2/3 atışı kapsar', daily.body.toPlainText())

    def test_daily_qc_uses_own_limits_and_keeps_them_after_a_profile_change(self):
        wire = self.root/'701.segd'
        other = self.root/'999.segd'
        wire.write_bytes(wired_record(701))
        other.write_bytes(record('3.1', ffid=999, channels=4))
        window = self.window
        window.add_paths([wire, other])
        self.wait_idle()
        window.open_context('sensorqc')
        panel = window.sensor_qc
        panel.daily_button.click()
        daily = panel.daily_window
        for key, fields in daily.measurement_limits.items():
            for field in (*fields, *panel.inputs[key]):
                field.clear()
        self.assertIn('alt veya üst sınır', daily.feedback.text())
        daily.targets['leakage_mohm'].setText('50')
        daily.run_button.click()
        self.assertIsNone(daily.job)
        self.assertIn('Leakage', daily.feedback.text())

        panel.inputs['leakage_mohm'][1].setText('10')
        panel.inputs['resistance_ohm'][0].setText('900')
        daily.measurement_limits['leakage_mohm'][0].setText('1,25')
        daily.run_button.click()
        self.wait_idle()
        self.assertEqual(daily.report['rules']['leakage_mohm'], (1.25, None))
        self.assertEqual(daily.report['rules']['resistance_ohm'], (900., None))
        self.assertTrue(daily.save_button.isEnabled())

        daily.close()
        panel.daily_button.click()
        self.assertEqual(tuple(field.text() for field in daily.measurement_limits['leakage_mohm']), ('1,25', ''))

        window.table.setCurrentCell(1, 0)
        self.wait_idle()
        self.assertFalse(panel.wired)
        self.assertFalse(daily.save_button.isEnabled())
        self.assertEqual(daily.measurement_limits['leakage_mohm'][0].text(), '1,25')
        daily.run_button.click()
        self.wait_idle()
        self.assertEqual(daily.report['rules'], {'leakage_mohm': (1.25, None)})
        self.assertEqual([shot['ffid'] for shot in daily.report['shots']], [701, 999])
        self.assertIn('Kablolu jeofon ölçüm profili doğrulanamadı', daily.body.toPlainText())
        self.assertTrue(daily.save_button.isEnabled())

        daily.measurement_limits['leakage_mohm'][1].setText('5')
        self.assertFalse(daily.save_button.isEnabled())
        self.assertFalse(daily.save_txt_button.isEnabled())
        self.assertIn('PDF ve TXT kaydetmek için yeniden değerlendirin', daily.feedback.text())

    def test_daily_qc_separates_partial_inventory_exclusions_and_measurement_coverage(self):
        partial, removed, unreadable = (self.root/name for name in ('701.segd', '702.segd', 'bozuk.segd'))
        partial.write_bytes(wired_record(701, leakage_at_third=3e6) + bytes(15))
        removed.write_bytes(wired_record(702))
        unreadable.write_bytes(bytes(15))
        window = self.window
        window.add_paths([partial, removed, unreadable])
        self.wait_idle()
        window.open_context('sensorqc')
        self.wait_idle()
        panel = window.sensor_qc
        row = next(i for i, entry in enumerate(window.entries) if getattr(entry, 'ffid', None) == 702)
        window.table.selectRow(row)
        window.remove_selected_shots()
        row = next(i for i, entry in enumerate(window.entries) if getattr(entry, 'ffid', None) == 701)
        window.table.selectRow(row)
        self.wait_idle()

        panel.inputs['leakage_mohm'][0].setText('1')
        panel.daily_button.click()
        daily = panel.daily_window
        daily.targets['leakage_mohm'].setText('60')
        daily.run_button.click()
        self.wait_idle()

        report = daily.report
        self.assertIsNotNone(report, daily.feedback.text())
        self.assertEqual(report['source_count'], 3)
        self.assertEqual([shot['ffid'] for shot in report['shots']], [701])
        self.assertEqual([shot['ffid'] for shot in report['removed_shots']], [702])
        self.assertEqual({path for path, *_ in report['diagnostics']}, {str(partial), str(unreadable)})
        self.assertEqual((report['indexed_traces'], report['verified_traces'], report['eligible_traces']), (4, 4, 3))
        leakage = report['metrics']['leakage_mohm']
        self.assertEqual(leakage['measured_traces'], 3)
        self.assertEqual(leakage['average'], (Fraction(200, 3), Fraction(200, 3)))
        resistance = report['metrics']['resistance_ohm']
        self.assertEqual((resistance['measured_traces'], resistance['measured_shots']), (3, 1))
        self.assertEqual(resistance['status'], 'unconfigured')
        self.assertEqual(report['limit_status'], 'pass')
        self.assertEqual(report['daily_status'], 'unknown')
        text = daily.body.toPlainText()
        self.assertIn('Günlük QC dışında bırakılan atışlar', text)
        self.assertIn('702 · 702.segd', text)
        self.assertIn('bozuk.segd', text)
        self.assertIn('Ölçülen iz / Payda', text)
        self.assertTrue(daily.save_button.isEnabled())

        window.add_paths([removed])
        self.assertFalse(daily.save_button.isEnabled())
        self.assertFalse(daily.save_txt_button.isEnabled())
        self.assertIn('PDF ve TXT kaydetmek için yeniden değerlendirin', daily.feedback.text())
