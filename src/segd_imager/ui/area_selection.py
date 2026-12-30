"""One shot-coordinate selection mode shared by all three analysis tools."""
from PySide6.QtCore import QObject, QSignalBlocker, Qt

from segd_imager.ui.toolpanels import ToolWindow


class AreaSelectionController(QObject):
    def __init__(self, owner, button):
        super().__init__(owner)
        self.owner, self.button = owner, button
        self.target = None
        self.active = False
        self._hidden = []
        button.toggled.connect(self.toggle)

    def inferred_target(self):
        if self.owner.waveform.region_tilt_mode:
            return 'spectrum'
        fk = getattr(self.owner, 'fk_window', None)
        if fk is not None and fk.isVisible():
            return 'fk'
        if self.owner._context_open and self.owner._context_key == 'cizgisel':
            return 'linear'
        return 'spectrum'

    def toggle(self, enabled):
        if enabled: self.begin(self.inferred_target())
        else: self.cancel(show=True)

    def begin(self, target, *, tilt=False):
        if target not in ('spectrum', 'fk', 'linear') or tilt and target != 'spectrum':
            raise ValueError('Unknown area selection target')
        wave = self.owner.waveform
        if not wave.has_timed_samples or tilt and wave.region is None:
            with QSignalBlocker(self.button): self.button.setChecked(False)
            return False
        if self.active: self.cancel(show=True)
        self.target, self.active = target, True
        self._hidden = [window for window in self.owner.findChildren(ToolWindow) if window.isVisible()]
        for window in self._hidden: window.hide()
        with QSignalBlocker(self.button): self.button.setChecked(True)
        self.owner.comparison.set_region_mode(True, tilt=tilt)
        self.owner.raise_()
        self.owner.activateWindow()
        self.owner.comparison.active_waveform.setFocus(Qt.FocusReason.OtherFocusReason)
        hint = ('Eğim ver · Köşeyi yukarı veya aşağı sürükleyin · Esc: temizle' if tilt else
                'Alan seç · İçinden taşı · Kenardan boyutlandır · Shift: yeni kutu · Ctrl: taşı · Esc: temizle')
        self.owner.statusBar().showMessage(hint)
        return True

    def _restore(self, show):
        windows, self._hidden = self._hidden, []
        if show and not self.owner._closing:
            for window in windows: window.show_tool()

    def cancel(self, *, show):
        if not self.active and not self.owner.waveform.region_mode: return False
        self.target, self.active = None, False
        with QSignalBlocker(self.button): self.button.setChecked(False)
        self.owner.comparison.set_region_mode(False)
        self.owner.statusBar().clearMessage()
        self._restore(show)
        return True

    def escape(self):
        """Discard the draft and finalized shared ROI without moving the camera."""
        wave = self.owner.waveform
        if not (self.active or wave.region_mode or wave.region is not None):
            return False
        self.cancel(show=True)
        wave.clear_region()
        self.owner.statusBar().showMessage('Analiz alanı temizlendi · Atış görünümü korundu.', 4000)
        return True

    def complete(self):
        target = self.target or self.inferred_target()
        self.target, self.active = None, False
        self._restore(True)
        # Keep Spectrum's established box-editing behavior. Workbenches return
        # to pan after receiving their requested box.
        if target != 'spectrum':
            with QSignalBlocker(self.button): self.button.setChecked(False)
            self.owner.comparison.set_region_mode(False)
        self.owner.statusBar().clearMessage()
        return target

    def publish(self, region, target):
        self.target = target
        try:
            self.owner.waveform.set_region(region)
        except Exception:
            self.target = None
            raise
        if self.target is not None: self.complete()  # identical ROI emits no signal
