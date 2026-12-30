"""Reversible raw inspection recipe; never retains or rewrites sample buffers."""
from copy import deepcopy

from PySide6.QtCore import QObject, QSignalBlocker

from segd_imager.render.field_filter import FilterRecipe
from segd_imager.render.gain import GainParameters
from segd_imager.ui.fieldfilters import filter_sampling_error


class RawReferenceController(QObject):
    REFERENCE_FIELDS = ('reference_scale', 'reference_source', 'reference_signature', 'reference_page')

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.saved = None
        self.changing = False

    @property
    def active(self): return self.saved is not None

    def _capture(self):
        w = self.owner.waveform
        return dict(recipe=self.owner.filter_controls.applied, parameters=w.gain_parameters,
                    fixed=w.gain, method=self.owner._applied_gain_method, locked=w.reference_locked,
                    reference={field: deepcopy(getattr(w, field)) for field in self.REFERENCE_FIELDS})

    @staticmethod
    def _baseline():
        return dict(recipe=FilterRecipe(None, None), parameters=GainParameters(), fixed=1., method='off',
                    locked=False, reference={field: None for field in RawReferenceController.REFERENCE_FIELDS})

    def _apply(self, state):
        owner, wave = self.owner, self.owner.waveform
        with QSignalBlocker(owner.reference_lock): owner.reference_lock.setChecked(state['locked'])
        wave.reference_locked = state['locked']
        for name, value in state['reference'].items(): setattr(wave, name, deepcopy(value))
        owner._configure_filter_recipe(state['recipe'])
        return owner.apply_gain_settings(state['parameters'], fixed_factor=state['fixed'], method=state['method'])

    def toggle(self, enabled, *, band_off=False):
        if bool(enabled) == self.active: return True
        if enabled:
            self.saved = self._capture()
        elif (self.owner.comparison.enabled and self.owner.comparison.purpose == 'filter_only'
              and ((self.saved['parameters'].varying and self.owner.comparison.amplitude_mode == 'shared')
                   or self.saved['method'] == 'legacy_trace')):
            self.owner._gain_error('Önce ortak genlik karşılaştırmasını kapatın veya ayrı şekil ölçeği seçin; önceki Gain böyle geri yüklenebilir.')
            self.owner.command_actions.refresh()
            return False
        candidate = self._baseline() if enabled else self.saved
        if not enabled:
            if band_off:
                # Restore the saved gain directly on the requested DC-only view.
                candidate = dict(candidate, recipe=FilterRecipe())
            issue = filter_sampling_error(candidate['recipe'], self.owner.filter_controls.intervals())
            if issue:
                self.owner._gain_error(f'Ham referans korundu. Önceki filtre bu kayda uygun değil. {issue}')
                self.owner.command_actions.refresh()
                return False
        self.changing = True
        try:
            success = self._apply(candidate)
            if success and not enabled:
                self.saved = None
            elif not success:
                if enabled:
                    self._apply(self.saved)
                    self.saved = None
                else:
                    self._apply(self._baseline())
                    self.owner._gain_error('Önceki işlem akışı bu kayda uygulanamadı. Ham referans korundu; uyumlu yeni Filter/Gain ayarları uygulayın.')
            return success
        finally:
            self.changing = False
            self.owner.command_actions.refresh()
            self.owner.display_changed()

    def discard(self):
        """A successfully applied new recipe starts a new processing view."""
        if self.active and not self.changing:
            self.saved = None
            self.owner.command_actions.refresh()
            self.owner.display_changed()

    def band_off_dc_on(self):
        if self.active:
            return self.toggle(False, band_off=True)
        return self.owner.apply_filter_recipe(FilterRecipe())
