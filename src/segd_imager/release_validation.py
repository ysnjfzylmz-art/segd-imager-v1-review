"""Opt-in packaged installation acceptance, using native Qt and read-only local sources.

Not run on normal startup. Results are written only to the explicitly requested
report directory. Uses the exact same widgets and worker/export path as the UI.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory
import time
import traceback


def validate_installation(args):
    from PySide6 import __version__ as qt_python_version
    from PySide6.QtCore import QEvent, QPointF, QTimer, QUrl, qVersion
    from PySide6.QtGui import QImage, QTextDocument
    from PySide6.QtWidgets import QApplication
    import numpy as np
    import scipy
    from segd_imager import __version__
    from segd_imager.ui.app import MainWindow, configure_app
    from segd_imager.ui.imageexport import main_snapshot
    from segd_imager.export.image_snapshot import PNG_METADATA_KEY
    from segd_imager.render.field_filter import FieldFilter, FilterRecipe
    from segd_imager.render.gain import GainParameters
    from segd_imager.render.region_spectrum import RegionSelection
    from segd_imager.qc.sensor_qc import FIELDS
    from segd_imager.io.segd.reader import Record
    from segd_imager.ui import sensorqcratios

    target = Path(args.validate_installation).resolve()
    if target.suffix.lower() != '.json':
        raise ValueError('Validation report must be a separate .json file.')
    sources = [Path(p).resolve() for p in args.files]
    # Avoid touching a source even if it was supplied with an unusual suffix.
    if target in sources:
        raise ValueError('Validation report cannot replace a source.')
    target.parent.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    configure_app(app)
    window = MainWindow(fullscreen_on_load=False)
    window.showMaximized()
    errors = []
    previous_hook = sys.excepthook
    sys.excepthook = lambda kind, error, tb: errors.append(f'{kind.__name__}: {error}')
    report = dict(schema_version=1, application_version=__version__,
                  frozen=bool(getattr(sys, 'frozen', False)),
                  executable=sys.executable, python=platform.python_version(),
                  os=platform.platform(), machine=platform.machine(),
                  numpy=np.__version__, scipy=scipy.__version__,
                  pyside6=qt_python_version, qt=qVersion(), qt_platform=app.platformName(),
                  checks=[], success=False)

    def check(value, label):
        if not value:
            raise AssertionError(label)
        report['checks'].append(label)

    def idle():
        deadline = time.monotonic()+90
        while window._workers or window._pending_paths or window.image_export.busy:
            app.processEvents()
            time.sleep(.005)
            if time.monotonic() > deadline:
                raise TimeoutError('Application worker timeout')
        for _ in range(4):
            app.processEvents()
        check(not errors, 'no_unhandled_qt_errors')

    def digest(path):
        h = hashlib.sha256()
        with Path(path).open('rb') as handle:
            for block in iter(lambda: handle.read(1024*1024), b''):
                h.update(block)
        return h.hexdigest()

    def export(snap, label):
        path = target.parent/(target.stem+'_'+label+'.png')
        window.image_export.start_save(path, snap)
        idle()
        check(window.image_export.last_error is None, 'export_'+label)
        image = QImage(str(path))
        check(not image.isNull(), 'read_png_'+label)
        meta = json.loads(image.text(PNG_METADATA_KEY))
        check(bool(meta['footer']['text']), 'annotated_'+label)
        return dict(path=path.name, width=image.width(), height=image.height(),
                    branch=meta.get('display_branch'))

    def shot_sensor_report(panel):
        # Use the report button and its PDF export entry; only the interactive
        # destination chooser is replaced in this explicit acceptance run.
        panel.ratio_button.click()
        idle()
        ratios = panel.ratio_window
        check(ratios is not None and ratios.isVisible() and
              ratios.report['record_uid'] == window.selected.uid,
              'sensor_shot_report_visible')
        data = ratios.report['receiver_map']
        check(data['complete'], 'sensor_shot_report_samples_verified')
        summary = dict(map_complete=data['complete'],
                       active_observations=data['active_observations'],
                       located_observations=data['located_observations'],
                       missing_observations=data['missing_observations'],
                       map_layers=len(data['layers']))
        if data['located_observations']:
            check(bool(data['layers']), 'sensor_shot_report_map_layers')
            for index in range(len(data['layers'])):
                image = ratios.body.document().resource(
                    QTextDocument.ResourceType.ImageResource, QUrl(f'qc:/receiver-map/{index}'))
                check(isinstance(image, QImage) and not image.isNull(),
                      f'sensor_shot_report_map_rendered_{index}')
            summary['map_status'] = 'passed'
        else:
            # The built-in demonstration has no verified metric coordinates.
            # Absence of geometry is reported, never fabricated to pass a map.
            summary.update(map_status='skipped',
                           map_skip_reason='no_usable_active_receiver_coordinates')
        path = target.parent/(target.stem+'_sensor_qc.pdf')
        check(path.resolve() not in sources, 'sensor_pdf_does_not_replace_source')
        choose = sensorqcratios.choose_pdf_file
        try:
            sensorqcratios.choose_pdf_file = lambda *_: path
            ratios.save_button.click()
            app.processEvents()
        finally:
            sensorqcratios.choose_pdf_file = choose
        check(path.is_file(), 'sensor_shot_report_pdf_created')
        contents = path.read_bytes()
        check(contents.startswith(b'%PDF-') and len(contents) > 1000,
              'sensor_shot_report_pdf_readable')
        figures = len(re.findall(rb'/Subtype\s*/Image', contents))
        check(figures >= 1+len(data['layers']), 'sensor_shot_report_pdf_figures')
        summary['pdf'] = dict(path=path.name, bytes=len(contents), embedded_images=figures)
        ratios.close()
        return summary

    def navigate_shots():
        original = window.selected
        count = sum(isinstance(entry, Record) and not window.table.isRowHidden(index)
                    for index, entry in enumerate(window.entries))
        if count < 2:
            report['navigation'] = dict(status='skipped', record_count=count,
                                        reason='fewer_than_two_visible_input_shots')
            return
        # Both directions use the same selection entry as the toolbar. If the
        # original is the final shot, visit its predecessor and return forward.
        direction = 1 if window._visible_record_row(1, shots_only=True) is not None else -1
        labels = {1: 'next_shot', -1: 'previous_shot'}
        check(window.move_record(direction, shots_only=True), labels[direction]+'_command')
        idle()
        neighbor = window.selected
        check(neighbor is not None and neighbor.uid != original.uid and
              window.waveform.preview is not None and
              window.waveform.preview.record_uid == neighbor.uid and
              window.waveform.has_timed_samples, labels[direction]+'_loaded')
        check(window.move_record(-direction, shots_only=True), labels[-direction]+'_command')
        idle()
        check(window.selected is not None and window.selected.uid == original.uid and
              window.waveform.preview is not None and
              window.waveform.preview.record_uid == original.uid and
              window.waveform.has_timed_samples, 'navigation_original_shot_restored')
        report['navigation'] = dict(status='passed', record_count=count,
                                    original_ffid=original.ffid, neighbor_ffid=neighbor.ffid,
                                    original_uid=original.uid, neighbor_uid=neighbor.uid)

    def exercise():
        try:
            check('stack' not in window.context_menu_actions and not hasattr(window, 'stack_preparation'),
                  'stack_absent_from_v1')
            check(window.menuBar().isVisible() and tuple(window.application_menus) ==
                  ('dosya','gorunum','filtre','kazanc','inceleme','sensorqc','raporlar','yardim'),
                  'application_menus_visible')
            check('cizgisel' not in window.context_menu_actions and
                  window.command_actions.save_diagnostic_image not in window.application_menus['raporlar'].actions(),
                  'development_diagnostic_hidden_from_menus')
            if sources:
                before = {str(p): digest(p) for p in sources}
                window.set_reader_profile(args.reader_profile)
                window.add_paths(sources)
            else:
                window.load_demo()
                before = {}
            idle()
            wave = window.waveform
            preview = wave.preview
            check(preview is not None and wave.has_timed_samples, 'segd_loaded')
            if not before:
                before = {window.selected.path: digest(window.selected.path)}
            report['record'] = dict(name=Path(window.selected.path).name,
                revision=window.selected.revision, format_code=window.selected.format_code,
                ffid=window.selected.ffid, loaded_traces=len(preview.traces),
                total_traces=preview.total_traces,
                samples_per_trace=sorted({len(a) for a in preview.samples}))
            check(len(preview.traces) == preview.total_traces, 'all_traces_loaded_within_budget')
            check(wave.trace_window == (0., float(preview.total_traces)), 'all_traces_visible_on_open')
            check(all(not a.flags.writeable for a in preview.samples), 'raw_buffers_readonly')
            original_arrays = [a.copy() for a in preview.samples]
            base_size = wave.size()
            for key, action in window.context_menu_actions.items():
                if key == 'sensorqc':
                    continue
                action.trigger()
                app.processEvents()
                check(wave.size() == base_size, 'stable_canvas_'+key)
            window.close_context()
            wide = len(preview.traces) > 1024
            for mode in ('wiggle', 'wtva', 'density'):
                if wide and mode != 'density':
                    wave.set_view(trace_window=(0., 48.))
                elif wide:
                    wave.reset_view()
                wave.set_mode(mode)
                app.processEvents()
                check(not wave.grab().isNull(), 'render_'+mode)
            wave.set_mode('density')
            extent = wave.extent
            wave.set_view((extent[0], extent[0]+(extent[1]-extent[0])*.6),
                          (0., max(1., len(preview.traces)*.6)))
            check(wave.window[1] < extent[1], 'viewport_zoom')
            wave.reset_view()
            # Exercise SciPy's frozen DLLs, then the same display gain entry as the UI.
            window.filter_controls.set_draft(FilterRecipe(FieldFilter('bandpass', (10., 80.), 4)))
            window.filter_controls.apply()
            check(not wave.display_status.get('error'), 'scipy_filter')
            check(window.apply_gain_settings(GainParameters(), fixed_factor=2., method='fixed'), 'fixed_gain')
            region = RegionSelection(wave.extent[0], wave.extent[1], 0, min(12, len(preview.traces)))
            wave.set_region(region)
            window.spectrum.set_region(region)
            window.spectrum.refresh()
            check(window.spectrum.region_result is not None, 'region_spectrum')
            report['images'] = [export(main_snapshot(window), 'main')]
            window.context_menu_actions['sensorqc'].trigger()
            idle()
            panel = window.sensor_qc
            check(panel.isVisible() and panel.model.rowCount() == preview.total_traces,
                  'sensor_table_covers_record')
            check(wave.size() == base_size, 'stable_canvas_sensorqc')
            panel.table.selectRow(0)
            check('Demux' in panel.header.toPlainText(), 'selected_trace_header_read')
            report['sensor_qc'] = dict(recorder_counts=dict(panel.recorder_counts),
                header_metrics=sum(bool(t.sensor_measurements) for t in window.selected.traces
                                   if t.channel_type == preview.traces[0].channel_type))
            with TemporaryDirectory() as folder:
                path = Path(folder)/'synthetic_validation_measurements.csv'
                with path.open('w', encoding='utf-8', newline='') as stream:
                    writer = csv.DictWriter(stream, FIELDS)
                    writer.writeheader()
                    for (ordinal, _, _), value in zip(panel.model.rows[:2], (5., 1.), strict=True):
                        writer.writerow(dict(record_uid=window.selected.uid, trace_index=ordinal,
                                             leakage_mohm=value, leakage_mv=.6, noise_db=-64,
                                             noise_db_reference='1 V RMS', tilt_pct=-2,
                                             test_reference='Synthetic validation only'))
                panel.import_csv(path)
                idle()
            check(panel.measurements is not None, 'sensor_csv_import')
            panel.inputs['leakage_mohm'][0].setText('2')
            panel.refresh()
            if panel.wired:
                header_values = [m.value for ordinal, trace in enumerate(window.selected.traces, 1)
                                 if ordinal not in panel.dead_reasons and trace.channel_type == 0x10
                                 for m in trace.sensor_measurements if m.key == 'leakage_mohm' and m.value is not None]
                check(panel.metric_counts['leakage_mohm']['fail'] == sum(value < 2 for value in header_values),
                      'sensor_live_leakage_threshold')
            else:
                check(panel.counts['pass'] == panel.counts['fail'] == 1 and
                      panel.counts['unknown'] == preview.total_traces - 2, 'sensor_live_leakage_threshold')
            panel.hide()
            plot = wave.plot_rect()
            point = QPointF(plot.left() + plot.width() * .5 / preview.total_traces, plot.center().y())
            wave.update_trace_hover(point)
            card = wave._trace_hover_label
            check(card.isVisible() and '-64 dB (ref. 1 V RMS)' in card.text() and
                  ((' MΩ' in card.text() and '0.6 mV' not in card.text()) if panel.wired else
                   ('0.6 mV' in card.text() and '-2 %' in card.text())), 'hover_card_reported_units')
            QApplication.sendEvent(wave, QEvent(QEvent.Type.Leave))
            check(not card.isVisible(), 'hover_card_cleared_on_leave')
            panel.clear_measurements()
            report['sensor_qc']['shot_report'] = shot_sensor_report(panel)
            panel.close()
            report['images'].append(dict(path=target.stem+'_window.png'))
            check(window.grab().save(str(target.parent/(target.stem+'_window.png'))), 'window_screenshot')
            check(all(np.array_equal(a, b, equal_nan=True) for a, b in zip(preview.samples, original_arrays)),
                  'raw_buffers_unchanged')
            navigate_shots()
            check(len(wave.preview.samples) == len(original_arrays) and
                  all(np.array_equal(a, b, equal_nan=True)
                      for a, b in zip(wave.preview.samples, original_arrays)),
                  'navigation_preserves_original_raw_samples')
            check(all(digest(p) == h for p, h in before.items()), 'source_sha256_unchanged')
            report['source_sha256'] = {Path(p).name: h for p, h in before.items()}
            report_path = target.parent/(target.stem+'_diagnostics.json')
            window.write_report(report_path)
            check('stack_preparation' not in json.loads(report_path.read_text(encoding='utf-8')),
                  'report_has_no_stack_preparation')
            report['success'] = True
        except Exception:
            report['error'] = traceback.format_exc()
        finally:
            report['unhandled_qt_errors'] = errors
            window.close()
            sys.excepthook = previous_hook
            target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            app.exit(0 if report['success'] else 2)

    QTimer.singleShot(0, exercise)
    return app.exec()
