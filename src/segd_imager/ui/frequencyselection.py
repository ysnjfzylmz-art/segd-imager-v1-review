"""Compact Frequency / Slope / Amplitude parameter tabs."""
from PySide6.QtCore import Signal, QSize
from PySide6.QtWidgets import (
    QWidget, QTabWidget, QFormLayout, QComboBox, QDoubleSpinBox, QLabel,
)

from segd_imager.qc.frequency_slope_amplitude import SelectionParameters


class FrequencySelectionControls(QTabWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setAccessibleName('Frequency Slope Amplitude parametreleri')
        self.setDocumentMode(True)
        self._forms = []
        for title in ('Frequency', 'Slope', 'Amplitude'):
            page = QWidget()
            form = QFormLayout(page)
            form.setContentsMargins(6, 10, 6, 10)
            form.setSpacing(8)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            self._forms.append(form)
            self.addTab(page, title)
        self.frequency_mode = self.combo(0, 'Mode', (('Off', 'off'), ('Low-pass', 'lowpass'),
            ('High-pass', 'highpass'), ('Band-pass', 'bandpass')))
        self.low = self.spin(0, 'Frequency Low (Hz)', .001, 500000, 5)
        self.high = self.spin(0, 'Frequency High (Hz)', .001, 500000, 120)
        self.frequency_taper = self.spin(0, 'Frequency Taper (Hz)', .001, 500000, 5)
        note = QLabel('Low / High tam geçirme sınırlarıdır. Taper, bandın dışındaki kosinüs geçiş genişliğidir.')
        note.setWordWrap(True)
        self._forms[0].addRow(note)
        self.slope_min = self.spin(1, 'Slope Min (ms/trace)', -100, 100, -.25)
        self.slope_max = self.spin(1, 'Slope Max (ms/trace)', -100, 100, .25)
        self.slope_taper = self.spin(1, 'Slope Taper (ms/trace)', 0, 100, .125)
        for spin in (self.slope_min, self.slope_max, self.slope_taper):
            spin.setSingleStep(.05)
        note = QLabel('Pozitif eğim: iz sırası arttıkça varış zamanı artar. Birim kanal sırasına göredir; m/s değildir.')
        note.setWordWrap(True)
        self._forms[1].addRow(note)
        self.amplitude_mode = self.combo(2, 'Mode', (('RMS Range', 'range'), ('Off', 'off')))
        self.amplitude_reference = self.combo(2, 'RMS Reference', (
            ('% of Frequency/Slope P98', 'percent'), ('Decode Units', 'decode')))
        self.rms_min = self.spin(2, 'RMS Min', 0, 1e12, 0)
        self.rms_max = self.spin(2, 'RMS Max', .000001, 1e12, 20)
        self.rms_window = self.spin(2, 'Window Length (ms)', .001, 2000, 40)
        self.amplitude_taper = self.spin(2, 'Amplitude Taper (%)', 0, 50, 20)
        note = QLabel('RMS, Frequency/Slope sonrasında ve Display Gain öncesinde ölçülür. Maksimumda geçiş sıfıra iner; ham kayıt değişmez.')
        note.setWordWrap(True)
        self._forms[2].addRow(note)
        self.frequency_mode.currentIndexChanged.connect(self._visibility)
        self.amplitude_mode.currentIndexChanged.connect(self._visibility)
        self.amplitude_reference.currentIndexChanged.connect(self._units)
        self.currentChanged.connect(self._update_size)
        self._visibility()
        self._units()

    def combo(self, page, label, items):
        control = QComboBox()
        for title, key in items:
            control.addItem(title, key)
        control.setMinimumWidth(0)
        control.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        control.setMinimumContentsLength(8)
        control.setAccessibleName(label)
        control.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self._forms[page].addRow(label, control)
        return control

    def spin(self, page, label, minimum, maximum, value):
        control = QDoubleSpinBox()
        control.setDecimals(6)
        control.setRange(minimum, maximum)
        control.setValue(value)
        control.setMinimumWidth(0)
        control.setAccessibleName(label)
        control.valueChanged.connect(lambda *_: self.changed.emit())
        self._forms[page].addRow(label, control)
        return control

    def _visibility(self, *_):
        mode = self.frequency_mode.currentData()
        self._forms[0].setRowVisible(self.low, mode in ('highpass', 'bandpass'))
        self._forms[0].setRowVisible(self.high, mode in ('lowpass', 'bandpass'))
        self._forms[0].setRowVisible(self.frequency_taper, mode != 'off')
        active = self.amplitude_mode.currentData() == 'range'
        for control in (self.amplitude_reference, self.rms_min, self.rms_max, self.rms_window, self.amplitude_taper):
            self._forms[2].setRowVisible(control, active)
        self._update_size()

    def _update_size(self, *_):
        if self.currentWidget() is not None:
            self.currentWidget().layout().activate()
        self.updateGeometry()

    def sizeHint(self):
        hint = super().sizeHint()
        page = self.currentWidget()
        return QSize(hint.width(), page.sizeHint().height()+self.tabBar().sizeHint().height()+8) if page else hint

    def minimumSizeHint(self):
        return self.sizeHint()

    def _units(self, *_):
        suffix = ' %' if self.amplitude_reference.currentData() == 'percent' else ' decode'
        self.rms_min.setSuffix(suffix)
        self.rms_max.setSuffix(suffix)

    def parameters(self):
        return SelectionParameters(
            frequency_mode=self.frequency_mode.currentData(), frequency_low_hz=self.low.value(),
            frequency_high_hz=self.high.value(), frequency_taper_hz=self.frequency_taper.value(),
            slope_min_ms_per_trace=self.slope_min.value(), slope_max_ms_per_trace=self.slope_max.value(),
            slope_taper_ms_per_trace=self.slope_taper.value(), amplitude_mode=self.amplitude_mode.currentData(),
            amplitude_reference=self.amplitude_reference.currentData(), rms_min=self.rms_min.value(),
            rms_max=self.rms_max.value(), rms_window_ms=self.rms_window.value(),
            amplitude_taper_percent=self.amplitude_taper.value())
