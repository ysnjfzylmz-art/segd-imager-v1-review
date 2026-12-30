# SEG-D Imager v1

Windows x64 üzerinde çalışan, SEG-D atış kayıtlarını salt okunur açan bir masaüstü kalite kontrol uygulamasıdır. Bu kaynak sürümünde test ve tanıtım verileri sentetik olarak üretilir.

## Kaynaktan çalıştırma

CPython 3.13 x64 ve PowerShell ile depo kökünde çalıştırın.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m segd_imager
```

İlk deneme için **Dosya → Sentetik örnek** komutunu kullanın.

## Atış inceleme

| İşlem | Kullanım |
|---|---|
| Kayıt seçimi | F6 ile atış listesini açın. Alt+P ve Alt+N ile önceki veya sonraki atışa geçin. Play ile ilerleyin, Esc ile durdurun. |
| Çizim | Görünüm menüsünde Yoğunluk, Wiggle, Wiggle dolgu veya Auto Display seçin. Otomatik mod, iz başına düşen fiziksel piksel sayısına göre değişir. |
| Yakınlaştırma | Fare tekerleği iki ekseni, Ctrl ile iz eksenini, Shift ile zaman eksenini değiştirir. Page Up ve Page Down seçili hat grubunu kaydırır. |
| Filtre ve kazanç | Uyumlu iki filtreyi sıralayabilir ve tek bir Gain yöntemi seçebilirsiniz. Genlik sürgüsü ekran ölçeğini değiştirir. |
| Karşılaştırma | İnceleme menüsünden ham ve işlenmiş sekmeleri açın. Tab ile görünümü değiştirin. |
| Spektrum | İncelemek istediğiniz alanı çizin, taşıyın veya köşesinden eğim verin. Esc seçimi temizler. |
| Sensör QC | Atış ve günlük raporlarda ölçüm kapsamını ve limit uygunluğunu inceleyin. Alıcı hatalarını haritada filtreleyin. Uygun koordinatlarda TXT, raporlarda PDF dışa aktarımı kullanın. |

### Kapsam

Okuyucu, desteklenen kayıtları başlık ve yapı kontrolleriyle ayırır. Revizyon numarası tek başına uyumluluk güvencesi vermez. [Uyumluluk matrisi](docs/segd/COMPATIBILITY_MATRIX.json) ve [okuyucu profilleri](src/segd_imager/io/segd/profiles.json) destek sınırlarını gösterir. Rev 1.0 için uzantısız ve süreye dayalı özel profil açık seçim gerektirir. Kaynak inceleme sürümünde bu profilin kodu `rev1-duration-8058` olarak adlandırılır.

Filtre ve Gain, tam çözünürlüklü gösterim örneklerinde çalışır. Çizim için kullanılan piksel verisi sayısal analize geri beslenmez. AGC sonrası genlikler fiziksel kalibrasyon veya AVO ölçümü olarak yorumlanamaz. Bu sürüm ham dosyaları düzenlemez ve stack üretmez.

## Sentetik doğrulama

```powershell
.\.venv\Scripts\python.exe tools/run_tests_isolated.py
.\.venv\Scripts\python.exe tools/check_review_source.py
```

İlk komut testleri ayrı Python süreçlerinde çalıştırır. Yerel test çıktıları `workspaces/` altında tutulur. İkinci komut Git indeksini denetler ve [örneklerin](fixtures/README.md) sentetik üreticiyle bayt düzeyinde eşleşmesini kontrol eder. Git ve tam bir çalışma kopyası gerektirir. Yayımlamadan önce değişiklikleri elle de inceleyin. Kayıt, saha raporu, ekran görüntüsü veya yerel çalışma klasörü eklemeyin.

## Derleme ve dağıtım

Bu depo bir kaynak inceleme kopyasıdır. Windows derleme tarifleri [packaging](packaging/) altında, bağımlılıklar [requirements.lock.txt](requirements.lock.txt) ve [requirements-build.lock.txt](requirements-build.lock.txt) dosyalarındadır. Daha önce dağıtılan bir v1 çalıştırılabilir dosyası için antivirüs uyarısı bildirilmiştir. Kaynak testleri herhangi bir ikili dosyanın güvenlik onayı sayılmaz. Bu güncellemeyle kurulum dosyası veya taşınabilir paket yayımlanmaz.
