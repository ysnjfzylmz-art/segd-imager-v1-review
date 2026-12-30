"""Method-specific AGC guidance for the Gain information window."""


_LOCAL_GAIN = (
    '\n\nYerel istatistik, Gain öncesi P98 referansının %35’ini hedefleyen kazanç katsayısını hesaplamak için kullanılır. '
    'Paydada sayısal bir alt sınır vardır. Maximum Gain (×) katsayıyı üstten sınırlar. '
    'Pencere tamamen sıfırsa, üç geçerli örneğe ulaşamıyorsa veya pozitif P98 yoksa katsayı 1× kalır.\n\n'
    'AGC zayıf gürültüyü de büyütebilir. Mutlak ve izler arası göreli genlik veya AVO için ham referansı inceleyin.'
)

TOPICS = {
    'overview': (
        'AGC · Method',
        'Automatic Gain Control, iz boyunca yerel genlik düzeyine göre kazancı değiştirir.',
        'Her örnekteki katsayı, o örneğin çevresindeki geçerli örneklerin genlik düzeyine göre hesaplanır. '
        'Window Length (ms) ölçüm aralığını, Maximum Gain (×) katsayının üst sınırını belirler.'),
    'rms': (
        'RMS AGC',
        'Merkezli hareketli pencerede kareler ortalamasının karekökünü kullanır.',
        'RMS = √(Σx² / N). Burada x geçerli örnekler, N ise bunların sayısıdır. '
        'Kareleme nedeniyle güçlü darbeler pencere ölçümünde belirgin ağırlık kazanır. '
        'Bir darbenin çevresindeki zayıf olayların gösterim kazancı düşebilir.' + _LOCAL_GAIN),
    'mean_abs': (
        'Mean Absolute AGC',
        'Merkezli hareketli pencerede mutlak genlik ortalamasını kullanır.',
        'Yerel düzey = Σ|x| / N. Burada x geçerli örnekler, N ise bunların sayısıdır. '
        'Pozitif ve negatif büyüklükler birlikte ölçülür. Büyük örneklerin katkısı mutlak büyüklükleriyle orantılıdır.'
        + _LOCAL_GAIN),
    'window': (
        'Window Length (ms)',
        'AGC’nin her örnekteki yerel genliği ölçtüğü pencerenin nominal süresidir.',
        'Pencere her örnekte merkezlenir. Yarı süre, örnek aralığına göre aşağı yuvarlanır. '
        'Tam bir pencere, merkez örneği ve her iki yanda en az bir örneği kapsar. '
        'İz uçları ve eksik örnek boşluklarında pencere kesintisiz geçerli bölümle sınırlanır. '
        'Geçerli sıfır genlikler hesaba katılır.\n\n'
        'Kısa pencere yerel değişimlere daha hızlı yanıt verir ve olay zarfını daha fazla değiştirebilir. '
        'Uzun pencere daha geniş bir zaman aralığının genliğini birlikte değerlendirir.'),
    'max_gain': (
        'Maximum Gain (×)',
        'AGC’nin her örneğe uygulayabildiği kazanç katsayısının üst sınırıdır.',
        'Örneğin üst sınır 10× iken hesaplanan 25× kazanç, 10× olarak uygulanır. '
        'Üst sınırı düşürmek çok düşük düzeyli sinyal ve gürültünün büyümesini sınırlar.'),
}
