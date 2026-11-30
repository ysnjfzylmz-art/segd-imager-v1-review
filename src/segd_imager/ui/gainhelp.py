"""One pinned entry point for read-only Gain / AGC guidance."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSignalBlocker, Qt
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QTextBrowser, QVBoxLayout

from segd_imager.ui.agchelp import TOPICS as AGC_TOPICS
from segd_imager.ui.gainselection import AGC_METHODS, LABELS


_BALANCE_PARAMETERS = (
    '\n\nEstimation Gate ölçüm aralığıdır. Loaded Samples yüklenmiş örnekleri kullanır. Time Gate için '
    'Gate Start dahildir ve Gate End hariçtir. Katsayı, ölçüm aralığından hesaplanır ve yüklenmiş izin tamamına uygulanır.\n\n'
    'Target Level, Gain öncesi P98 referansının (R) katıdır. Katsayı, Target Level × R / iz istatistiği olarak hesaplanır '
    've izin geçerlilik ve kazanç sınırları uygulanır. İzler arası genlik oranı değişir. AVO için ham referansı inceleyin.'
)

TOPICS = {
    'overview': (
        'Gain · Method',
        'Gösterimdeki genlik ölçeğini belirler.',
        'Method listesinden bir yöntem seçin. Görünüme uygula, seçili yöntemi ve taslak ayarlarını etkinleştirir. '
        'Bir yöntemin açıklamasını Bilgi konusu listesinden açabilirsiniz.'),
    'off': (
        LABELS['off'],
        'Gain yöntemini kapatır ve yöntem çarpanını 1× yapar.',
        'Referans ölçeği, Clip ve ana ekrandaki Genlik kontrolü kendi ayarlarına göre çalışır.'),
    'fixed': (
        LABELS['fixed'],
        'Tüm örneklere aynı pozitif genlik çarpanını uygular.',
        'Gain Factor, doğrusal çarpandır. Gain (dB) aynı çarpanın desibel karşılığıdır. '
        'dB = 20 × log10(Gain Factor). Örneğin 1× = 0 dB ve 2× ≈ +6,02 dB.'),
    'rms': (
        LABELS['rms'],
        'Her iz için kareler ortalamasının karekökünden tek katsayı hesaplar.',
        'İstatistik √(Σx² / N) ile hesaplanır. x, aralıktaki geçerli örnekler, N ise bunların sayısıdır. '
        'Büyük genlikli darbeler kareleme nedeniyle sonucu belirgin etkileyebilir.' + _BALANCE_PARAMETERS),
    'mean_abs': (
        LABELS['mean_abs'],
        'Her iz için mutlak genlik ortalamasından tek katsayı hesaplar.',
        'İstatistik Σ|x| / N ile hesaplanır. x, aralıktaki geçerli örnekler, N ise bunların sayısıdır. '
        'Her örneğin katkısı mutlak büyüklüğüyle orantılıdır.' + _BALANCE_PARAMETERS),
    'absolute_peak': (
        LABELS['absolute_peak'],
        'Her iz için en büyük mutlak genlikten tek katsayı hesaplar.',
        'İstatistik seçili aralıktaki max(|x|) değeridir. Tek bir yüksek genlikli darbe iz ölçeğini belirleyebilir.'
        + _BALANCE_PARAMETERS),
    'absolute_quantile': (
        LABELS['absolute_quantile'],
        'Her iz için mutlak genlik dağılımının seçili yüzdeliğinden tek katsayı hesaplar.',
        'Quantile, kullanılan yüzdelik düzeyidir. Örneğin 98, |x| dağılımının 98. yüzdeliğini kullanır. '
        'Ara sıralar doğrusal enterpolasyonla hesaplanır. 100 girildiğinde en büyük mutlak değer kullanılır.'
        + _BALANCE_PARAMETERS),
    'power': (
        LABELS['power'],
        'İz başlangıcından itibaren zamana bağlı bir üs eğrisi uygular.',
        'Time Exponent (p) boyutsuz üstür. Pozitif p kazancı zamanla artırır, negatif p azaltır. '
        'Time Floor (ms) başlangıçtaki etkin süreye bir alt sınır koyar. Reference Time (s) kazancın 1× olduğu '
        'etkin süredir ve Time Floor değerine eşit veya ondan büyük olmalıdır.\n\n'
        'g(t) = [max(t, Time Floor) / Reference Time]ᵖ. Formülde tüm süreler saniyedir.'),
    'exponential_db': (
        LABELS['exponential_db'],
        'İz başlangıcından itibaren dB cinsinden sabit eğimli kazanç uygular.',
        'Rate, saniye başına genlik kazancıdır (dB/s). Pozitif değer kazancı artırır, negatif değer azaltır. '
        't, izin başlangıcından itibaren saniyedir. Kazanç 0. saniyede 1× ile başlar. '
        'g(t) = 10^(Rate × t / 20).'),
    'knots_db': (
        LABELS['knots_db'],
        'Kullanıcının tanımladığı zaman–kazanç noktalarından gösterim eğrisi oluşturur.',
        'Time (s), iz başlangıcına göre düğüm zamanıdır. En az iki düğüm girin ve zamanları artan sırada verin. '
        'Gain (dB), o düğümün genlik kazancıdır. Düğümler arasında dB değerleri doğrusal değişir. '
        'İlk ve son düğümün dışında en yakın uç değeri kullanılır.'),
    'legacy_trace': (
        LABELS['legacy_trace'],
        'Her izi kendi mutlak genlik P98 düzeyiyle ölçekler.',
        'P98, Gain öncesi mutlak genliklerin 98. yüzdeliğidir. Çok düşük P98 değerlerinde sayısal bir taban uygulanır. '
        'İz başına ölçekleme zayıf izleri ve gürültüyü belirginleştirebilir. '
        'İzler arası genlik karşılaştırmasında ortak ölçeği kullanın.'),
    'reference': (
        'Reference & Clip',
        'Çizim ölçeğini ve ekranda gösterilen genlik aralığını belirler.',
        'Record / Page P98, Gain öncesi mutlak genliklerin ortak 98. yüzdeliğidir. '
        'Reference Lock, uyumlu gösterim bağlamında bu ölçeği sabit tutar. Reset Reference ölçeği yeniden hesaplatır. '
        'Clip, çizilmiş genliği referansın verilen katında sınırlar.'),
    'validity': (
        'Advanced · Validity',
        'İz dengelemesinde kullanılacak örnek kapsamını ve genlik tabanını belirler.',
        'Min. Valid Samples, aralıktaki asgari geçerli örnek sayısıdır. Min. Valid Fraction, asgari geçerli örnek '
        'yüzdesidir. Geçerli sıfırlar hesaba katılır.\n\n'
        'Absolute Floor, örneklerin biriminde sabit tabandır. Relative Floor, Gain öncesi P98 referansının katıdır. '
        'Etkin taban bu iki değerin büyüğüdür. İstatistik tabana eşit veya daha düşükse, referans yoksa ya da '
        'örnek kapsamı yetersizse dengeleme 1× kalır.'),
}
TOPICS.update({f'agc_{key}': topic for key, topic in AGC_TOPICS.items()})


class GainInfoDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner, Qt.WindowType.Tool)
        self.setWindowTitle('Gain / AGC · Bilgi')
        self.setAccessibleName('Gain ve AGC yöntem ve parametre bilgisi')
        self.setModal(False)
        self.resize(590, 485)
        self.setMinimumSize(410, 360)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        row = QHBoxLayout()
        label = QLabel('Bilgi konusu')
        self.topic_selector = QComboBox()
        self.topic_selector.setAccessibleName('Gain ve AGC bilgi konusu')
        for key, (title, _, _) in TOPICS.items():
            self.topic_selector.addItem(title, key)
        label.setBuddy(self.topic_selector)
        row.addWidget(label)
        row.addWidget(self.topic_selector, 1)
        layout.addLayout(row)
        self.title, self.summary, self.context = (QLabel() for _ in range(3))
        self.title.setStyleSheet('font-size: 13pt; font-weight: 600; color: #183f5d;')
        self.context.setStyleSheet('color: #526b80; font-size: 9pt;')
        for field in (self.title, self.summary, self.context):
            field.setWordWrap(True)
            layout.addWidget(field)
        self.body = QTextBrowser()
        self.body.setStyleSheet('QTextBrowser { border: 1px solid #dce5ee; border-radius: 5px; padding: 8px; background: white; }')
        self.body.setAccessibleName('Kazanç yöntemi, parametreleri ve kullanım sınırları')
        layout.addWidget(self.body, 1)
        actions = QHBoxLayout()
        actions.addStretch()
        self.close_button = QPushButton('Kapat')
        self.close_button.setAccessibleName('Gain ve AGC bilgisini kapat')
        self.close_button.clicked.connect(self.close)
        actions.addWidget(self.close_button)
        layout.addLayout(actions)

    def event(self, event):
        if event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Escape:
            event.accept()
            return True
        return super().event(event)


class GainHelpControls(QObject):
    """Show the exact draft method and read parameter values for its help card."""
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.dialog = None
        self.last_topic = 'overview'
        controls = owner.gain_controls
        controls.method_selector.currentIndexChanged.connect(self._method_selected)
        for field in (owner.gain, owner.agc_window, owner.agc_max_gain):
            field.valueChanged.connect(self.refresh_if_open)
        owner.waveform.display_changed.connect(self.refresh_if_open)

    def _method_selected(self, *_):
        self.last_topic = self.owner.gain_controls.method_key()
        self.refresh_if_open()

    def show_selected(self, *_):
        self.show_topic(self.owner.gain_controls.method_key())

    def show_topic(self, topic):
        if topic not in TOPICS:
            raise ValueError('Bilinmeyen Gain bilgi başlığı.')
        if self.dialog is None:
            self.dialog = GainInfoDialog(self.owner)
            self.dialog.topic_selector.currentIndexChanged.connect(self._topic_selected)
        self.last_topic = topic
        self._refresh()
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()
        self.dialog.close_button.setFocus()

    def _topic_selected(self, _):
        self.last_topic = self.dialog.topic_selector.currentData()
        self._refresh()

    def refresh_if_open(self, *_):
        if self.dialog is not None and self.dialog.isVisible():
            self._refresh()

    def _refresh(self):
        dialog, owner = self.dialog, self.owner
        controls = owner.gain_controls
        title, summary, detail = TOPICS[self.last_topic]
        with QSignalBlocker(dialog.topic_selector):
            dialog.topic_selector.setCurrentIndex(dialog.topic_selector.findData(self.last_topic))
        dialog.title.setText(title)
        dialog.summary.setText(summary)
        context = self._parameter_context(controls.method_key())
        dialog.context.setText(context)
        dialog.context.setVisible(bool(context))
        dialog.body.setPlainText(detail)

    def _parameter_context(self, draft_method):
        owner, topic = self.owner, self.last_topic
        active_method = owner._applied_gain_method
        applied = owner.waveform.gain_parameters
        if topic == 'fixed':
            draft = f'Taslak Gain Factor · {owner.gain.value():g}×'
            return draft + (f'\nUygulanmış · {owner.waveform.gain:g}×' if active_method == topic else '')
        if topic in AGC_METHODS:
            lines = []
            if draft_method == topic:
                lines.append(f'Taslak · {owner.agc_window.value():g} ms · {owner.agc_max_gain.value():g}×')
            if active_method == topic:
                lines.append(f'Uygulanmış · {applied.agc_window_ms:g} ms · {applied.agc_max_gain:g}×')
            return '\n'.join(lines)
        if topic == 'agc_window':
            draft = f'{owner.agc_window.value():g} ms'
            active = f'{applied.agc_window_ms:g} ms'
        elif topic == 'agc_max_gain':
            draft = f'{owner.agc_max_gain.value():g}×'
            active = f'{applied.agc_max_gain:g}×'
        else:
            return ''
        status = f'Uygulanmış · {active}' if active_method in AGC_METHODS else 'Uygulanmış AGC · Off'
        return f'Taslak · {draft}\n{status}'
