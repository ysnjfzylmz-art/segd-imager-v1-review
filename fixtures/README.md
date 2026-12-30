# Sentetik SEG-D örnekleri

[Üretici](../tools/build_synthetic_fixtures.py), [bağımsız test koduyla](../tests/fixture_factory.py) 12 farklı örnek oluşturur. Kaynak tabloları ve SHA-256 değerleri [manifest.json](manifest.json) içindedir. Uygulamadaki demo, `SYN-31-BE` örneğinin birebir kopyasıdır.

| Revizyon | Örnek sayısı | Sınanan yapılar |
|---|---:|---|
| 1.0 | 1 | Süreye dayalı örnek sayısı, iz başlangıcı ve skew |
| 2.0 ve 2.1 | 2 | Birden çok kayıt ve IEEE32 örnekler |
| 3.0 | 4 | Temel kayıt, isteğe bağlı başlıklar, örnek kodları ve sensör blokları |
| 3.1 | 5 | İki bayt sırası, isteğe bağlı başlıklar, örnek kodları ve sensör blokları |

Git çalışma kopyasında `python tools/check_review_source.py` komutu, örnekleri geçici bir klasörde yeniden üretir ve Git indeksindeki baytları doğrular. Geniş atış, eksik örnek, karışık kanal grubu ve bozuk kayıt sınırları ayrıca testlerde bellekte üretilir. Sentetik testler tüm üretici varyantlarını veya fiziksel kalibrasyonu doğrulamaz.
