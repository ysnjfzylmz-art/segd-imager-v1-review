"""Read-only filter descriptions embedded in the Filter tool."""
from PySide6.QtWidgets import QComboBox, QLabel, QTextBrowser, QVBoxLayout, QWidget

from segd_imager.render.field_filter import FILTER_NAMES


_BUTTERWORTH_CUTOFF = ('İleri–geri uygulamada birleşik genlik cevabı, tek geçiş cevabının karesidir. Tasarım kesimlerinde '
                       'tek geçişte −3 dB, iki geçişin birleşik cevabında yaklaşık −6 dB görülür.')
_EDGE_NOTE = 'Uçlarda, boşluk kenarlarında ve keskin olayların çevresinde salınım oluşabilir. İlk varışı ham izde doğrulayın.'

TOPICS = {
    'off': ('Bu filtre sırası atlanır. İki sıra da Off olarak uygulanırsa frekans filtreleme ve DC merkezleme kapalıdır. '
            'Gain ve çizim ölçeği kendi ayarlarını kullanır.'),
    'dc': ('Her izin yüklenmiş, sonlu örneklerinin işaretli aritmetik ortalamasını o izden çıkarır. '
           'Bu işlem sabit ofseti giderir. Yavaş değişen trend izde kalabilir.\n\n'
           'Ayarlanabilir parametresi yoktur. Tek başına veya 2. filtre olarak, Gain’den önce uygulanır.'),
    'cosine': ('Frekans bölgesinde dört köşeli bir geçiş bandı uygular. f1 ve f4 cevap genliğinin sıfır olduğu sınırlar, '
               'f2 ve f3 birim genlikli geçiş bandının uçlarıdır. Köşeler Hz cinsinden artan sırada ve Nyquist altında olmalıdır. '
               'Daha dar bir geçiş, daha uzun bir uç uzatması ve daha uzun kesintisiz iz gerektirir.'),
    'lowpass': ('Düşük frekansları geçirir, yüksek frekansları zayıflatır. Cutoff (Hz) geçişin kesim frekansıdır. '
                'Order (N), Butterworth tasarım derecesidir. Derece arttıkça geçiş keskinleşir.\n\n' + _BUTTERWORTH_CUTOFF),
    'highpass': ('Yüksek frekansları geçirir, düşük frekansları zayıflatır. Cutoff (Hz) geçişin kesim frekansıdır. '
                 'Order (N), Butterworth tasarım derecesidir. Derece arttıkça geçiş keskinleşir.\n\n' + _BUTTERWORTH_CUTOFF),
    'bandpass': ('Seçilen frekans bandını geçirir, bandın altını ve üstünü zayıflatır. Low Cutoff (Hz) ve '
                 'High Cutoff (Hz) alt ve üst kesimlerdir. Order (N), Butterworth geçişinin keskinliğini belirler.\n\n'
                 + _BUTTERWORTH_CUTOFF),
    'narrowband': ('Dar bir frekans aralığını incelemek için kullanılır. Center (Hz), girilen kesimlerin orta noktasıdır. '
                   'Bandwidth (Hz), iki kesim arasındaki toplam genişliktir. Kesimler Center ± Bandwidth/2 ile belirlenir. '
                   'Order (N), Butterworth geçişinin keskinliğini belirler.\n\n' + _BUTTERWORTH_CUTOFF),
    'notch': ('Center (Hz) çevresindeki dar frekans aralığını bastırır. Boyutsuz Notch Q büyüdükçe çentik daralır.\n\n'
              'Center/Q, tek geçişin −3 dB bant genişliğidir. İleri–geri uygulamada aynı kenarlardaki birleşik '
              'zayıflama yaklaşık −6 dB olur.'),
}


class FilterInfo(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        self.topic = QComboBox()
        self.topic.setAccessibleName('Filtre bilgi başlığı')
        self.topic.addItem('Off', 'off')
        for key, label in FILTER_NAMES.items():
            self.topic.addItem(label, key)
        self.context = QLabel()
        self.context.setWordWrap(True)
        self.body = QTextBrowser()
        self.body.setAccessibleName('Filtre açıklaması ve parametreler')
        self.body.setMinimumHeight(165)
        layout.addWidget(self.topic)
        layout.addWidget(self.context)
        layout.addWidget(self.body)
        self.topic.currentIndexChanged.connect(self._explain)
        self._draft = ()
        self._intervals = ()
        self._explain()

    def refresh(self, recipe, intervals):
        self._draft = (recipe.first, recipe.second)
        self._intervals = intervals
        self._explain()

    def select_method(self, mode):
        self.topic.setCurrentIndex(self.topic.findData(mode))

    def _explain(self):
        mode = self.topic.currentData()
        spectral = mode not in ('off', 'dc')
        self.context.setVisible(spectral)
        if spectral:
            if self._intervals:
                self.context.setText(f'Yüklenen izlerin en düşük Nyquist sınırı · {.5 / max(self._intervals):g} Hz')
            else:
                self.context.setText('Nyquist sınırı için örnekleme aralığı bilinen bir atış açın.')
        else:
            self.context.clear()
        current = [f'{i}. filtre taslağı · {step.label()}' for i, step in enumerate(self._draft, 1)
                   if step is not None and step.mode == mode]
        text = TOPICS[mode]
        if spectral:
            text += '\n\n' + _EDGE_NOTE
        if current:
            text += '\n\n' + '\n'.join(current)
        self.body.setPlainText(text)
