# SEG-D Imager 1.0.0

Windows x64 için bir SEG-D görüntüleme ve saha kalite kontrolü uygulamasının v1.0.0 kaynak inceleme kopyasıdır.

- Uygulama ve salt okunur SEG-D okuyucusu `src/segd_imager/` altında.
- Windows açılış kodu, PyInstaller tarifi, Inno Setup tarifi ve lisans bildirimleri `packaging/` altında.
- Test, sentetik veri üretimi ve dağıtım doğrulama araçları `tests/`, `fixtures/` ve `tools/` altında.
- Örnek veri listeleri ve SHA-256 değerleri `fixtures/manifest.json` ve `src/segd_imager/resources/manifest.json` içinde. Aktarılan ham kayıtların tamamı sentetik.
- Okuyucu profilleri ve kanıt kapsamı `docs/segd/COMPATIBILITY_MATRIX.json` içinde.

## Kaynaktan çalıştırma

Derlemede Windows x64 ve CPython 3.13.13 kullanıldı. Windows PowerShell’de proje dizininden:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m segd_imager
```

Uygulamayı **Dosya > Sentetik örnek** ile inceleyin. Başlangıç noktası `src/segd_imager/__main__.py` ve `src/segd_imager/ui/app.py`.

## Kaynak kontrolleri

```powershell
$env:PYTHONPATH = 'src'
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m unittest tests.test_reader tests.test_gain tests.test_sensor_qc tests.test_sensor_qc_combinations tests.test_daily_sensor_qc_combinations tests.test_receiver_fault_map tests.test_shot_receiver_map tests.test_daily_receiver_map tests.test_filter_help_ui tests.test_gain_unified_ui
```

## Windows paketi üretimi

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-build.lock.txt
.\.venv\Scripts\python.exe tools/build_windows_release.py --output-dir dist/release-v1
```

Kurulumlu paket için Inno Setup 7.1.1 x64 kullanıldı. `packaging/segd_imager_installer.iss` dosyasını ISCC ile derlerken `AppBundle` değeri olarak yeni üretilen `SEG-D-Imager-v1.0.0-win64` klasörünün tam yolunu, `InstallerOutput` değeri olarak hedef klasörün tam yolunu verin. Her iki dağıtım aynı uygulama derlemesini kullanır.

## İncelenen sürümün kimliği

Dağıtılan v1.0.0 `SEG-D-Imager.exe` için referans SHA-256:
`1edba322e8a99a53b5ef65cc6afb1bed01735b94774d7af9f4d6a72b417baf51`.

Karantina kaydında görülen tespit etiketi `TROJ.Win32.TRX.XXPE50F13036`. Dosya güvenlik incelemesi bekliyor. Bu arşiv kaynak incelemesi içindir. Üretilen ikili dosyanın özeti derleme zamanına ve ortama bağlı olarak değişebilir.
