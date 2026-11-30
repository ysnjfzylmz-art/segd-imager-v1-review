"""Compact, draft-first controls for display gain in the existing side panel.

This module edits parameters only.  The window owns validation, gain computation,
and atomic application; neither the raw samples nor the viewer layout lives here.
"""
from __future__ import annotations

import math
from dataclasses import replace

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QSignalBlocker, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
    QHeaderView, QHBoxLayout, QLabel, QLayout, QPushButton, QSizePolicy, QSpinBox,
    QStackedWidget, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from segd_imager.render.gain import MAX_SAMPLES, GainParameters
from segd_imager.ui.gainselection import METHODS, AGC_METHODS, BALANCE_METHODS, CURVE_METHODS, LABELS


_GROUP_STYLE = """
QGroupBox { border: 1px solid #dce5ee; border-radius: 5px;
    margin-top: 9px; padding: 10px 8px 7px 8px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left;
    left: 8px; padding: 0 4px; color: #204761; }
QGroupBox QLabel { font-weight: 400; }
"""


class _CompactDoubleSpinBox(QDoubleSpinBox):
    """Keep editable precision without filling the narrow form with zeroes."""
    def textFromValue(self, value):
        text = self.locale().toString(value, 'f', self.decimals())
        if self.decimals():
            text = text.rstrip('0').rstrip(self.locale().decimalPoint())
        return text

    def minimumSizeHint(self):
        return QSize(74, super().minimumSizeHint().height())

    def sizeHint(self):
        return QSize(104, super().sizeHint().height())


class GainFactorSpinBox(_CompactDoubleSpinBox):
    """Canonical fixed factor with concise text and retained decimal precision."""


class _DisclosureGroup(QGroupBox):
    """Hide a body without changing the enabled state of its owned controls.

    A checkable QGroupBox changes every child's enabled state.  That would
    override comparison-mode restrictions when this disclosure is reopened.
    """
    def __init__(self, title):
        super().__init__()
        self.setAccessibleName(title)
        self.setStyleSheet('QGroupBox { border: 1px solid #dce5ee; border-radius: 5px; margin: 0; padding: 0; }')
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 7)
        layout.setSpacing(7)
        self.header = QToolButton()
        self.header.setText(title)
        self.header.setAccessibleName(title+' · aç / kapat')
        self.header.setCheckable(True)
        self.header.setArrowType(Qt.ArrowType.RightArrow)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header.setStyleSheet('QToolButton { border: 0; background: transparent; padding: 3px 0; color: #204761; font-weight: 600; text-align: left; } QToolButton:focus { border: 1px solid #267fb4; }')
        layout.addWidget(self.header)
        self.header.toggled.connect(self._disclosed)

    def _disclosed(self, checked):
        self.header.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self.toggled.emit(checked)

    def setCheckable(self, checkable):
        # This is a disclosure; child enablement belongs to the window.
        return None

    def setChecked(self, checked):
        self.header.setChecked(checked)

    def isChecked(self):
        return self.header.isChecked()


class _CurrentPageStack(QStackedWidget):
    """A short selected form must not reserve the tallest hidden form's size."""
    def sizeHint(self):
        current = self.currentWidget()
        return current.sizeHint() if current is not None else QSize(0, 0)

    def minimumSizeHint(self):
        current = self.currentWidget()
        return current.minimumSizeHint() if current is not None else QSize(0, 0)


class _PinnedFooter(QWidget):
    """Reserve space inside the existing scroll page for reachable actions."""
    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self._viewport = page.viewport()
        self.setObjectName('gainFooter')
        self.setStyleSheet('QWidget#gainFooter { background: white; border-top: 1px solid #dce5ee; }')
        self.setFixedHeight(150)
        page.setViewportMargins(0, 0, 0, self.height())
        page.installEventFilter(self)
        self._viewport.installEventFilter(self)
        self._place()

    def _place(self):
        # The scroll bar is outside the viewport.  Keep every action inside
        # the usable width even when QAbstractScrollArea shows that bar.
        viewport = self._viewport.geometry()
        self.setGeometry(viewport.left(), max(0, self.page.height()-self.height()),
                         viewport.width(), self.height())
        self.raise_()

    def eventFilter(self, watched, event):
        if watched in (self.page, self._viewport) and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._place()
            QTimer.singleShot(0, self, self._place)
        return super().eventFilter(watched, event)


class GainCurvePreview(QWidget):
    """Small parameter preview, deliberately independent of shot data and LOD."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._points = [(0., 0.), (1., 0.)]
        self._error = ''
        self.setFixedHeight(92)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName('Zamana bağlı kazanç eğrisi önizlemesi')
        self.setToolTip('Kazanç parametrelerinin önizlemesi. Veri veya yansıma tahmini değildir; düşey ölçek genlik dB’dir.')

    def set_curve(self, points, error=''):
        self._points = points
        self._error = error
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor('#f8fbfd'))
        painter.setPen(QPen(QColor('#dce5ee'), 1))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 4, 4)
        rect = QRectF(34., 9., max(1., self.width()-43.), 59.)
        painter.setPen(QPen(QColor('#e3ebf2'), 1))
        for value in (-60., 0., 60.):
            y = rect.top() + (60.-value)/120.*rect.height()
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)
        painter.setPen(QColor('#6d7c8a'))
        painter.drawText(QRectF(2., rect.top()-5., 28., 14.), Qt.AlignmentFlag.AlignRight, '+60')
        painter.drawText(QRectF(2., rect.center().y()-7., 28., 14.), Qt.AlignmentFlag.AlignRight, '0')
        painter.drawText(QRectF(2., rect.bottom()-8., 28., 14.), Qt.AlignmentFlag.AlignRight, '−60')
        if self._error:
            painter.setPen(QColor('#9c4d26'))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, 'Eğriyi kontrol edin')
            return
        points = self._points
        if not points:
            return
        start, stop = points[0][0], points[-1][0]
        span = max(stop-start, 1e-12)
        path = QPainterPath()
        for index, (time_s, db) in enumerate(points):
            point = QPointF(rect.left()+(time_s-start)/span*rect.width(),
                            rect.top()+(60.-max(-60., min(60., db)))/120.*rect.height())
            if index:
                path.lineTo(point)
            else:
                path.moveTo(point)
        painter.setPen(QPen(QColor('#267fb4'), 1.8))
        painter.drawPath(path)
        painter.setPen(QColor('#6d7c8a'))
        painter.drawText(QRectF(rect.left(), 71., rect.width(), 16.),
                         Qt.AlignmentFlag.AlignLeft, f'{start:g} s')
        painter.drawText(QRectF(rect.left(), 71., rect.width(), 16.),
                         Qt.AlignmentFlag.AlignRight, f'{stop:g} s · dB')


class GainControls:
    """Draft gain form; the existing fixed multiplier remains canonical."""
    def __init__(self, owner, page):
        self.owner = owner
        self.page = page
        self._updating = True
        self._applied = GainParameters()
        self._rebuild_existing_page()
        self.method_selector = self._combo(METHODS, 'Gain Method')
        page.addWidget(self._label('Method'))
        page.addWidget(self.method_selector)
        self.method_hint = self._label('Veriye göre tek yöntem seçin; ayarlar Görünüme uygula ile etkinleşir.')
        self.method_hint.setStyleSheet('color: #62778b; font-size: 9pt;')
        page.addWidget(self.method_hint)
        self.off_info = self._label('Gain kapalı. Ortak gösterim referansı ve Clip ayrı çizim ayarlarıdır.')
        page.addWidget(self.off_info)
        self.legacy_info = self._label('Per-Trace P98 (Legacy): izler arası genlik kıyaslanmaz. Başka bir Gain yöntemiyle birleştirilmez.')
        page.addWidget(self.legacy_info)

        fixed = self.fixed_group = self._group('Fixed / Static Gain')
        self.gain_db = self._double(-20., 20.*math.log10(20.), 0., 4, 1., ' dB',
                                    'Fixed / Static Gain, amplitude dB')
        fixed_row = QWidget()
        fixed_layout = QHBoxLayout(fixed_row)
        fixed_layout.setContentsMargins(0, 0, 0, 0)
        fixed_layout.setSpacing(7)
        # Nested forms must publish their label + field minimum to the card.
        # Otherwise the scroll layout can shrink a column below its spin box
        # and clip its lower half when another family expands.
        fixed_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        for label, control in (('Gain Factor', owner.gain), ('Gain (dB)', self.gain_db)):
            column = QWidget()
            column_layout = QVBoxLayout(column)
            column_layout.setContentsMargins(0, 0, 0, 0)
            column_layout.setSpacing(4)
            column_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
            column_layout.addWidget(self._label(label))
            control.setMinimumWidth(0)
            control.setMaximumWidth(16777215)
            control.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            column_layout.addWidget(control)
            fixed_layout.addWidget(column)
        self._body(fixed).addWidget(fixed_row)
        self._hint(fixed, '× / dB · taslak ayarlar')
        page.addWidget(fixed)
        owner.gain.setDecimals(max(6, owner.gain.decimals()))
        owner.gain.valueChanged.connect(self._factor_changed)
        self.gain_db.valueChanged.connect(self._db_changed)
        self._factor_changed(owner.gain.value())

        balance = self.balance_group = self._group('Trace Balancing')
        self.balance_options = QWidget()
        options = self._form(self.balance_options)
        self.target_level = self._double(.000001, 1000., 1., 6, .1, ' × R', 'Target Level')
        self.quantile_percent = self._double(.001, 100., 98., 3, 1., ' %', 'Absolute Quantile Percent')
        self.quantile_label = self._label('Quantile')
        options.addRow(self._label('Target Level'), self.target_level)
        options.addRow(self.quantile_label, self.quantile_percent)
        self.gate_mode = self._combo([
            ('Loaded Samples', 'loaded'), ('Time Gate', 'gate'),
        ], 'Estimation Gate')
        options.addRow(self._label('Estimation Gate'), self.gate_mode)
        self.gate_widget = QWidget()
        gate_form = self._form(self.gate_widget)
        self.gate_start_ms = self._double(-86400000., 86400000., 0., 6, 10., ' ms', 'Gate Start (ms)')
        self.gate_stop_ms = self._double(-86400000., 86400000., 1000., 6, 10., ' ms', 'Gate End (ms, exclusive)')
        gate_form.addRow(self._label('Gate Start'), self.gate_start_ms)
        gate_form.addRow(self._label('Gate End · excl.'), self.gate_stop_ms)
        options.addRow(self.gate_widget)
        self._body(balance).addWidget(self.balance_options)
        self.balance_hint = self._hint(balance, 'Her iz, aralıktan hesaplanan tek katsayıyla ölçeklenir.')
        self.balance_hint.setToolTip('İzler arası genlik oranı değişir. Mutlak genlik ve AVO incelemesinde ham referansı kullanın.')
        page.addWidget(balance)

        curve = self.curve_group = self._group('Time-Variant Gain')
        self.anchor_info = self._hint(curve, 'Zaman sıfırı: her izin başlangıcı. Pan / zoom bu referansı değiştirmez.')
        self.curve_stack = _CurrentPageStack()
        self.curve_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        off = QWidget()
        off_form = self._form(off)
        off_form.addRow(self._label('Zamana bağlı çarpan uygulanmaz.'))
        self.curve_stack.addWidget(off)
        power = QWidget()
        power_form = self._form(power)
        self.power_exponent = self._double(-20., 20., 0., 4, .1, '', 'Time Exponent (p)')
        self.power_floor_ms = self._double(.000001, 86400000., 10., 6, 1., ' ms', 'Time Floor (ms)')
        self.power_reference_s = self._double(.000000001, 86400., 1., 9, .1, ' s', 'Reference Time (s)')
        power_form.addRow(self._label('Time Exponent (p)'), self.power_exponent)
        power_form.addRow(self._label('Time Floor'), self.power_floor_ms)
        power_form.addRow(self._label('Reference Time'), self.power_reference_s)
        self.curve_stack.addWidget(power)
        exponential = QWidget()
        exponential_form = self._form(exponential)
        self.rate_db_per_second = self._double(-1000., 1000., 0., 4, 1., ' dB/s', 'Rate (dB/s)')
        exponential_form.addRow(self._label('Rate'), self.rate_db_per_second)
        self.curve_stack.addWidget(exponential)
        knots = QWidget()
        knots_layout = QVBoxLayout(knots)
        knots_layout.setContentsMargins(0, 0, 0, 0)
        knots_layout.setSpacing(6)
        self.knots_table = QTableWidget(2, 2)
        self.knots_table.setAccessibleName('User-Defined Curve: Time (s), Gain (dB)')
        self.knots_table.setHorizontalHeaderLabels(['Time (s)', 'Gain (dB)'])
        self.knots_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.knots_table.verticalHeader().setVisible(False)
        self.knots_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.knots_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.knots_table.setMinimumWidth(0)
        self.knots_table.setFixedHeight(135)
        self.knots_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._set_knots(((0., 0.), (1., 0.)))
        knots_layout.addWidget(self.knots_table)
        buttons = QHBoxLayout()
        self.add_knot_button = QPushButton('Düğüm ekle')
        self.add_knot_button.setAccessibleName('Kazanç eğrisine düğüm ekle')
        self.remove_knot_button = QPushButton('Kaldır')
        self.remove_knot_button.setAccessibleName('Seçili kazanç düğümünü kaldır')
        buttons.addWidget(self.add_knot_button)
        buttons.addWidget(self.remove_knot_button)
        knots_layout.addLayout(buttons)
        self.curve_stack.addWidget(knots)
        self._body(curve).addWidget(self.curve_stack)
        self.curve_preview = GainCurvePreview()
        self._body(curve).addWidget(self.curve_preview)
        self.curve_hint = self._hint(curve, 'Yalnız gösterim eğrisi; fiziksel düzeltme değildir.')
        self.curve_hint.setToolTip('Önizleme kazanç eğrisini gösterir. Zamana bağlı ölçek dalga biçimini ve spektrumu değiştirebilir.')
        page.addWidget(curve)

        self.agc_group = self._group('Automatic Gain Control')
        agc = QWidget()
        agc_form = self._form(agc)
        self.owner.agc_window = self._double(1., 10000., 500., 2, 25., ' ms', 'AGC Window Length (ms)')
        self.owner.agc_max_gain = self._double(1., 1000., 20., 2, 1., ' ×', 'AGC Maximum Gain (×)')
        agc_form.addRow(self._label('Window Length (ms)'), self.owner.agc_window)
        agc_form.addRow(self._label('Maximum Gain (×)'), self.owner.agc_max_gain)
        self._body(self.agc_group).addWidget(agc)
        page.addWidget(self.agc_group)

        owner.normalization.setEnabled(False)
        self.reference_group = self._group('Reference & Clip', disclosure=True)
        self.reference_group.setCheckable(True)
        self.reference_group.setChecked(False)
        self.reference_content = QWidget()
        reference_form = self._form(self.reference_content)
        reference_form.addRow(self._label('Reference'), owner.normalization)
        reference_form.addRow(owner.reference_lock)
        if getattr(owner, 'reference_reset', None) is not None:
            reference_form.addRow(owner.reference_reset)
        owner.clip_spin.setMaximumWidth(16777215)
        reference_form.addRow(self._label('Clip'), owner.clip_spin)
        legacy_info = self._label('Reference, uygulanmış Method tarafından belirlenir. Legacy P98 yalnız Method listesinden uygulanır. Clip çizimi sınırlar.')
        legacy_info.setStyleSheet('color: #62778b; font-size: 9pt;')
        reference_form.addRow(legacy_info)
        self._body(self.reference_group).addWidget(self.reference_content)
        self.reference_content.hide()
        self.reference_group.toggled.connect(self.reference_content.setVisible)
        page.addWidget(self.reference_group)

        self.advanced_group = self._group('Advanced · Validity', disclosure=True)
        self.advanced_group.setCheckable(True)
        self.advanced_group.setChecked(False)
        self.advanced_content = QWidget()
        advanced = self._form(self.advanced_content)
        self.minimum_valid_samples = QSpinBox()
        self.minimum_valid_samples.setRange(1, MAX_SAMPLES)
        self.minimum_valid_samples.setValue(32)
        self.minimum_valid_samples.setAccessibleName('Min. Valid Samples')
        self.minimum_valid_fraction = self._double(.001, 100., 80., 3, 1., ' %', 'Min. Valid Fraction (%)')
        self.absolute_floor = self._double(0., 1e12, 0., 9, .001, '', 'Absolute Floor (base sample unit)')
        self.relative_floor = self._double(0., 1., 1e-6, 9, 1e-6, ' × R', 'Relative Floor (reference multiple)')
        advanced.addRow(self._label('Min. Valid Samples'), self.minimum_valid_samples)
        advanced.addRow(self._label('Min. Valid Fraction'), self.minimum_valid_fraction)
        advanced.addRow(self._label('Absolute Floor'), self.absolute_floor)
        advanced.addRow(self._label('Relative Floor'), self.relative_floor)
        info = self._label('Örnek kapsamı yetersizse veya iz istatistiği tabanı aşmıyorsa dengeleme 1× kalır.')
        advanced.addRow(info)
        self._body(self.advanced_group).addWidget(self.advanced_content)
        self.advanced_content.hide()
        self.advanced_group.toggled.connect(self.advanced_content.setVisible)
        page.addWidget(self.advanced_group)

        self.footer = _PinnedFooter(page)
        footer_layout = QVBoxLayout(self.footer)
        footer_layout.setContentsMargins(12, 7, 12, 7)
        footer_layout.setSpacing(5)
        self.draft_hint = self._label('Ayarlar yalnız görüntülemeyi etkiler; ham kayıt korunur.')
        self.draft_hint.setAccessibleName('Kazanç taslak ayar durumu')
        self.draft_hint.setStyleSheet('color: #62778b; font-size: 9pt;')
        footer_layout.addWidget(self.draft_hint)
        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.apply_button = QPushButton('Görünüme uygula')
        self.apply_button.setObjectName('primary')
        self.apply_button.setAccessibleName('Kazanç ayarlarını görünüme uygula')
        self.apply_button.setMinimumWidth(0)
        self.apply_button.setStyleSheet('padding: 7px 8px;')
        action_row.addWidget(self.apply_button, 3)
        self.reset_button = QPushButton('Sıfırla')
        self.reset_button.setAccessibleName('Görüntü kazancı ayarlarını sıfırla')
        self.reset_button.setToolTip('Sabit kazanç, iz dengeleme ve zaman eğrisini sıfırla. Bant, viewport ve ham veri değişmez.')
        self.reset_button.setMinimumWidth(0)
        self.reset_button.setStyleSheet('padding: 7px 8px;')
        action_row.addWidget(self.reset_button, 2)
        footer_layout.addLayout(action_row)
        self.status = self._label('Yalnız gösterim · Dengeleme ve zaman eğrisi kapalı.')
        self.status.setAccessibleName('Uygulanmış kazanç durumu ve uyarıları')
        self.status.setMaximumHeight(60)
        footer_layout.addWidget(self.status, 1)
        self.status.setStyleSheet('color: #48677e; font-size: 9pt;')

        self.apply_button.clicked.connect(self._apply)
        self.reset_button.clicked.connect(self._reset)
        self.add_knot_button.clicked.connect(self._add_knot)
        self.remove_knot_button.clicked.connect(self._remove_knot)
        self.gate_mode.currentIndexChanged.connect(self._visibility_changed)
        self.method_selector.currentIndexChanged.connect(self._visibility_changed)
        self.knots_table.itemChanged.connect(self._draft_changed)
        for widget in (self.target_level, self.quantile_percent, self.gate_start_ms,
                       self.gate_stop_ms, self.power_exponent, self.power_floor_ms,
                       self.power_reference_s, self.rate_db_per_second,
                       self.minimum_valid_samples, self.minimum_valid_fraction,
                       self.absolute_floor, self.relative_floor, owner.agc_window, owner.agc_max_gain):
            widget.valueChanged.connect(self._draft_changed)
        self._updating = False
        self._visibility_changed()
        self.set_parameters(self._applied)

    @staticmethod
    def _label(text):
        label = QLabel(text)
        label.setWordWrap(True)
        label.setMinimumWidth(0)
        label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        return label

    @staticmethod
    def _form(parent):
        form = QFormLayout(parent)
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(7)
        form.setVerticalSpacing(7)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        return form

    @staticmethod
    def _body(group):
        return group.layout()

    def _group(self, title, disclosure=False):
        if disclosure:
            return _DisclosureGroup(title)
        group = QGroupBox(title)
        group.setMinimumWidth(0)
        group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        group.setStyleSheet(_GROUP_STYLE)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 10, 8, 7)
        layout.setSpacing(7)
        return group

    def _field(self, group, text, widget):
        row = QWidget()
        self._form(row).addRow(self._label(text), widget)
        self._body(group).addWidget(row)

    def _hint(self, group, text):
        label = self._label(text)
        label.setStyleSheet('color: #62778b; font-size: 9pt;')
        self._body(group).addWidget(label)
        return label

    @staticmethod
    def _combo(items, accessible_name):
        combo = QComboBox()
        for text, value in items:
            combo.addItem(text, value)
        combo.setMinimumWidth(0)
        combo.setMinimumContentsLength(6)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setAccessibleName(accessible_name)
        return combo

    @staticmethod
    def _double(low, high, value, decimals, step, suffix, accessible_name):
        spin = _CompactDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setSuffix(suffix)
        spin.setValue(value)
        spin.setMinimumWidth(0)
        spin.setMinimumHeight(30)
        spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        spin.setAccessibleName(accessible_name)
        spin.setKeyboardTracking(False)
        return spin

    def _factor_changed(self, factor):
        factor = self.owner.gain.value()
        with QSignalBlocker(self.gain_db):
            self.gain_db.setValue(20.*math.log10(factor))
        self._draft_changed()

    def _db_changed(self, db):
        self.owner.gain.setValue(10.**(db/20.))
        # Read back the canonical precision/range after the owner updates.
        self._factor_changed(self.owner.gain.value())

    def method_key(self):
        return self.method_selector.currentData()

    def balance_key(self):
        key = self.method_key()
        return key if key in BALANCE_METHODS else 'off'

    def curve_key(self):
        key = self.method_key()
        return key if key in CURVE_METHODS else 'off'

    def _visibility_changed(self, *_):
        key = self.method_key()
        self.fixed_group.setVisible(key == 'fixed')
        self.balance_group.setVisible(key in BALANCE_METHODS)
        self.curve_group.setVisible(key in CURVE_METHODS)
        self.agc_group.setVisible(key in AGC_METHODS)
        self.off_info.setVisible(key == 'off')
        self.legacy_info.setVisible(key == 'legacy_trace')
        self.advanced_group.setVisible(key in BALANCE_METHODS)
        balancing = self.balance_key() != 'off'
        quantile = self.balance_key() == 'absolute_quantile'
        self.balance_options.setVisible(balancing)
        self.balance_hint.setVisible(balancing)
        self.quantile_label.setVisible(quantile)
        self.quantile_percent.setVisible(quantile)
        self.gate_widget.setVisible(self.gate_mode.currentData() == 'gate')
        self.curve_stack.setCurrentIndex(('off', *CURVE_METHODS).index(self.curve_key()))
        self.curve_stack.updateGeometry()
        active_curve = self.curve_key() != 'off'
        self.curve_stack.setVisible(active_curve)
        self.anchor_info.setVisible(active_curve)
        self.curve_preview.setVisible(active_curve)
        self.curve_hint.setVisible(active_curve)
        self._draft_changed()

    def _draft_changed(self, *_):
        if self._updating:
            return
        self.draft_hint.setText('Taslak değişiklikler · Görünüme uygula ile etkinleşir.')
        self._update_preview()

    def _scroll_to(self, widget):
        if not self._updating and widget.isVisible():
            QTimer.singleShot(0, self.page, lambda:self.page.ensureWidgetVisible(widget, 0, 12))

    def _rebuild_existing_page(self):
        """Reuse the window's widgets and signal bindings, removing old labels."""
        keep = {getattr(self.owner, name, None) for name in
                ('gain', 'clip_spin', 'normalization', 'reference_lock', 'reference_reset')}
        form = self.page.form
        while form.count():
            item = form.takeAt(0)
            widget = item.widget()
            if widget is not None:
                if widget in keep:
                    widget.setParent(None)
                else:
                    widget.hide()
                    widget.deleteLater()
        form.addStretch()

    def _set_knots(self, knots):
        with QSignalBlocker(self.knots_table):
            self.knots_table.setRowCount(len(knots))
            for row, (time_s, db) in enumerate(knots):
                self.knots_table.setItem(row, 0, QTableWidgetItem(f'{time_s:.12g}'))
                self.knots_table.setItem(row, 1, QTableWidgetItem(f'{db:.12g}'))

    def _knots(self):
        points = []
        for row in range(self.knots_table.rowCount()):
            try:
                pair = tuple(float(self.knots_table.item(row, column).text().strip())
                             for column in range(2))
            except (AttributeError, ValueError):
                raise ValueError(f'{row+1}. düğümde zaman ve kazanç sayısal olmalıdır.') from None
            if not all(math.isfinite(value) for value in pair):
                raise ValueError(f'{row+1}. düğümde zaman ve kazanç sonlu olmalıdır.')
            points.append(pair)
        if not 2 <= len(points) <= 128:
            raise ValueError('Eğri için 2–128 düğüm gereklidir.')
        if any(right[0] <= left[0] for left, right in zip(points, points[1:])):
            raise ValueError('Düğüm zamanları kesin artmalı; yinelenen zaman olmamalıdır.')
        return tuple(points)

    def _add_knot(self):
        if self.knots_table.rowCount() >= 128:
            self.set_error('En fazla 128 kazanç düğümü kullanılabilir.')
            return
        try:
            points = self._knots()
            self._set_knots((*points, (points[-1][0]+1., points[-1][1])))
            self.knots_table.selectRow(self.knots_table.rowCount()-1)
            self._draft_changed()
        except ValueError as error:
            self.set_error(str(error))

    def _remove_knot(self):
        if self.knots_table.rowCount() <= 2:
            self.set_error('Eğri için en az iki düğüm kalmalıdır.')
            return
        row = self.knots_table.currentRow()
        if row < 0:
            self.set_error('Kaldırmak için bir düğüm seçin.')
            return
        self.knots_table.removeRow(row)
        self._draft_changed()

    def parameters(self):
        """Only the selected method contributes; hidden drafts are never inputs."""
        key = self.method_key()
        if key in BALANCE_METHODS:
            gate = None
            if self.gate_mode.currentData() == 'gate':
                gate = (self.gate_start_ms.value()/1000., self.gate_stop_ms.value()/1000.)
            return replace(GainParameters(), balance_mode=key, target_level=self.target_level.value(),
                quantile_percent=self.quantile_percent.value(), gate_seconds=gate,
                minimum_valid_samples=self.minimum_valid_samples.value(),
                minimum_valid_fraction=self.minimum_valid_fraction.value()/100.,
                absolute_floor=self.absolute_floor.value(), relative_floor=self.relative_floor.value())
        if key in AGC_METHODS:
            return replace(GainParameters(), agc_mode=key.removeprefix('agc_'),
                           agc_window_ms=self.owner.agc_window.value(), agc_max_gain=self.owner.agc_max_gain.value())
        if key == 'power':
            return replace(GainParameters(), curve_mode=key, power_exponent=self.power_exponent.value(),
                power_floor_seconds=self.power_floor_ms.value()/1000., power_reference_seconds=self.power_reference_s.value())
        if key == 'exponential_db':
            return replace(GainParameters(), curve_mode=key, rate_db_per_second=self.rate_db_per_second.value())
        if key == 'knots_db':
            return replace(GainParameters(), curve_mode=key, knots_db=self._knots())
        return GainParameters()

    def set_parameters(self, params, *, fixed_factor=None, method=None, reset=False):
        """Load committed active fields; retain independent inactive drafts."""
        from segd_imager.ui.gainselection import validate_selection
        fixed = self.owner.waveform.gain if fixed_factor is None else fixed_factor
        key = validate_selection(params, fixed, method)
        self._updating = True
        try:
            self.method_selector.setCurrentIndex(self.method_selector.findData(key))
            if key == 'fixed' or reset:
                self.owner.gain.setValue(fixed)
                self._factor_changed(fixed)
            if key in BALANCE_METHODS or reset:
                self.target_level.setValue(params.target_level)
                self.quantile_percent.setValue(params.quantile_percent)
                self.gate_mode.setCurrentIndex(self.gate_mode.findData('gate' if params.gate_seconds else 'loaded'))
                if params.gate_seconds:
                    self.gate_start_ms.setValue(params.gate_seconds[0]*1000.)
                    self.gate_stop_ms.setValue(params.gate_seconds[1]*1000.)
                elif reset:
                    self.gate_start_ms.setValue(0.)
                    self.gate_stop_ms.setValue(1000.)
                self.minimum_valid_samples.setValue(params.minimum_valid_samples)
                self.minimum_valid_fraction.setValue(params.minimum_valid_fraction*100.)
                self.absolute_floor.setValue(params.absolute_floor)
                self.relative_floor.setValue(params.relative_floor)
            if key in AGC_METHODS or reset:
                self.owner.agc_window.setValue(params.agc_window_ms)
                self.owner.agc_max_gain.setValue(params.agc_max_gain)
            if key == 'power' or reset:
                self.power_exponent.setValue(params.power_exponent)
                self.power_floor_ms.setValue(params.power_floor_seconds*1000.)
                self.power_reference_s.setValue(params.power_reference_seconds)
            if key == 'exponential_db' or reset:
                self.rate_db_per_second.setValue(params.rate_db_per_second)
            if key == 'knots_db' or reset:
                self._set_knots(params.knots_db)
            self._applied = params
            self._visibility_changed()
        finally:
            self._updating = False
        self.draft_hint.setText('Uygulanmış yöntem: '+LABELS[key])
        self._update_preview()

    def _update_preview(self):
        mode = self.curve_key()
        try:
            if mode == 'knots_db':
                points = self._knots()
            else:
                stop = max(2., self.power_reference_s.value()*2.) if mode == 'power' else 2.
                points = []
                for index in range(101):
                    time_s = stop*index/100.
                    if mode == 'power':
                        floor_s = self.power_floor_ms.value()/1000.
                        reference_s = self.power_reference_s.value()
                        if reference_s < floor_s:
                            raise ValueError('Referans zamanı tabandan küçük olamaz.')
                        db = 20.*self.power_exponent.value()*math.log10(max(time_s, floor_s)/reference_s)
                    elif mode == 'exponential_db':
                        db = self.rate_db_per_second.value()*time_s
                    else:
                        db = 0.
                    points.append((time_s, db))
            self.curve_preview.set_curve(points)
        except (ValueError, OverflowError) as error:
            self.curve_preview.set_curve([], str(error))

    def _apply(self):
        try:
            params = self.parameters()
            if self.owner.apply_gain_settings(params, fixed_factor=self.owner.gain.value() if self.method_key()=='fixed' else 1., method=self.method_key()):
                self._applied = params
                self.draft_hint.setText('Uygulanmış ayarlar · Yalnız gösterim.')
        except (ValueError, ArithmeticError) as error:
            self.set_error(str(error))

    def _reset(self):
        self.owner.reset_gain_settings()

    def set_error(self, message):
        self.status.setStyleSheet('color: #9c4d26; font-size: 9pt;')
        full = 'Uygulanmadı · '+str(message)
        self.status.setText(full if len(full) <= 200 else full[:197]+'…')
        self.status.setToolTip(full)

    def refresh_status(self, report):
        """Show a bounded human summary, not the potentially large report."""
        if not isinstance(report, dict):
            self.status.setStyleSheet('color: #48677e; font-size: 9pt;')
            self.status.setText(str(report or 'Veri yüklenince kazanç durumu hesaplanır.'))
            return
        if report.get('error'):
            self.set_error(report['error'])
            return
        labels = {'off': 'Off', 'rms': 'RMS', 'mean_abs': 'Mean Absolute',
                  'absolute_peak': 'Absolute Peak', 'absolute_quantile': 'Absolute Quantile',
                  'power': 'Power Law', 'exponential_db': 'Exponential', 'knots_db': 'User-Defined Curve'}
        params = report.get('parameters', {})
        if not isinstance(params, dict):
            params = {}
        balance = params.get('balance_mode', self._applied.balance_mode)
        curve = params.get('curve_mode', self._applied.curve_mode)
        parts = ['Uygulanmış: '+LABELS.get(getattr(self.owner, '_applied_gain_method', 'off'), 'Off')+
                 (f' · {self.owner.waveform.gain:g}×' if getattr(self.owner, '_applied_gain_method', 'off')=='fixed' else '')]
        scope = self.owner.processing_scope_text()
        if scope:
            parts.append(scope)
        if report.get('status') == 'waiting':
            parts.append('Atış örnekleri bekleniyor.')
        groups = report.get('reference', {}).get('groups', ())
        if groups:
            parts.append(f'{len(groups)} kanal grubunda ayrı P98')
            without_reference = sum(group['value'] is None for group in groups)
            if without_reference:
                parts.append(f'{without_reference} grupta pozitif P98 yok · Gain 1×')
        agc = report.get('agc')
        if agc is not None:
            parts.append(f"{agc['window_ms']:g} ms · {agc['maximum_gain']:g}×")
            if not agc['reference_available']:
                parts.append('Pozitif P98 yok, kazanç 1×')
            elif agc['neutral_valid_samples']:
                parts.append(f"{agc['neutral_valid_samples']} geçerli örnek 1× kaldı")
        for key, text in (('unscalable_trace_count', 'iz ölçeklenemedi'),
                          ('insufficient_valid_trace_count', 'izde kapsam yetersiz'),
                          ('gain_limited_samples', 'örnekte kazanç sınırlandı')):
            value = report.get(key)
            if isinstance(value, int) and value:
                parts.append(f'{value} {text}')
        counts = {}
        limited_balance_traces = limited_time_samples = limited_compound_samples = 0
        for trace in report.get('per_trace', ()):
            if isinstance(trace, dict):
                trace_status = trace.get('balance_status')
                counts[trace_status] = counts.get(trace_status, 0)+1
                limited_balance_traces += int(bool(trace.get('balance_limited')))
                value = trace.get('gain_limited_samples', 0)
                if isinstance(value, int):
                    limited_compound_samples += value
                curve_details = trace.get('time_curve', {})
                if isinstance(curve_details, dict):
                    value = curve_details.get('limited_samples', 0)
                    if isinstance(value, int):
                        limited_time_samples += value
        for key, text in (('unscalable', 'iz ölçeklenemedi'),
                          ('insufficient_valid', 'izde geçerli kapsam yetersiz'),
                          ('insufficient_loaded_coverage', 'izde kapı yüklenmiş aralık dışında')):
            if counts.get(key):
                parts.append(f'{counts[key]} {text}')
        # Stage counts are distinct; they can concern the same samples and
        # must never be added together as a unique "affected samples" count.
        limits = []
        if limited_balance_traces:
            limits.append(f'Dengeleme sınırı: {limited_balance_traces} iz')
        if limited_time_samples:
            limits.append(f'Zaman katsayısı sınırı: {limited_time_samples} örnek')
        if limited_compound_samples:
            limit_label = 'AGC sınırı' if agc is not None else 'Birleşik kazanç sınırı'
            limits.append(f'{limit_label}: {limited_compound_samples} örnek')
        if limits:
            # Limits precede the recipe so a constrained footer visibly
            # signals limiting, while its tooltip retains every detail.
            parts = limits+parts
        self.status.setStyleSheet('color: #48677e; font-size: 9pt;')
        full = '\n'.join(parts)
        self.status.setText(full if len(full) <= 200 else full[:197]+'…')
        self.status.setToolTip(full)
