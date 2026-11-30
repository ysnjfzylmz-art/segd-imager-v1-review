"""One QAction per file/export operation, shared by contextual shortcuts."""
from PySide6.QtCore import QObject, QSignalBlocker
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QToolButton


class CommandActions(QObject):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.actions = {}
        self.open_files = self._action('open_files', 'Dosya ekle…',
            lambda: owner.choose_files(parent=owner.context_sidebar if owner.context_sidebar.isVisible() else owner))
        self.open_files.setShortcut(QKeySequence.StandardKey.Open)
        owner.addAction(self.open_files)
        self.open_folder = self._action('open_folder', 'Klasör ekle…', owner.choose_folder)
        self.reload = self._action('reload', 'Kaynakları yeniden tara', owner.reload_sources)
        self.demo = self._action('demo', 'Sentetik örnek', owner.load_demo)
        self.about = self._action('about', 'Hakkında…', owner.show_about)
        self.save_image = self._action('save_image', 'Atış görüntüsü · PNG…', lambda: owner.image_export.save_main())
        self.save_diagnostic_image = self._action('save_diagnostic_image', 'Çizgisel gürültü görüntüsü · PNG…',
                                                 lambda: owner.image_export.save_diagnostic())
        self.save_report = self._action('save_report', 'Teknik tanı · JSON…', owner.export_report)
        self.raw_reference = self._action('raw_reference', 'Ham referans', owner.toggle_raw_reference)
        self.raw_reference.setCheckable(True)
        self.raw_reference.setToolTip('Geçici ham görünüm: filtre/DC/Gain kapalı, 1× ve Record/Page P98. '
                                     'Kapatınca önceki işlem ayarları geri gelir. Yeni filtre/Gain uygulamak yeni akışı sürdürür.')
        self.band_off_dc_on = self._action('band_off_dc_on', 'Bantı kapat · DC açık', owner.band_off_dc_on)
        self.band_off_dc_on.setToolTip('Frekans filtrelerini kapatır, DC Removal (Mean) açar. '
                                     'Etkin Gain, çizim türü ve zoom korunur.')

    def _action(self, name, text, callback):
        action = QAction(text, self.owner)
        action.setData(name)
        action.triggered.connect(callback)
        self.actions[name] = action
        return action

    @staticmethod
    def button(action, parent=None, *, text=None):
        button = QToolButton(parent)
        button.setDefaultAction(action)
        if text is not None: button.setText(text)
        return button

    def refresh(self):
        timed = self.owner.waveform.has_timed_samples
        exporter = getattr(self.owner, 'image_export', None)
        busy = exporter is not None and exporter.busy
        self.save_image.setEnabled(timed and not busy)
        diagnostic = getattr(self.owner, 'linear_noise_controls', None)
        self.save_diagnostic_image.setEnabled(not busy and diagnostic is not None and diagnostic.result is not None)
        self.raw_reference.setEnabled(timed or self.owner.raw_reference.active)
        with QSignalBlocker(self.raw_reference):
            self.raw_reference.setChecked(self.owner.raw_reference.active)
        self.band_off_dc_on.setEnabled(timed and (self.owner.raw_reference.active or
                                                 self.owner.waveform.filter_active or not self.owner.waveform.center_dc))
