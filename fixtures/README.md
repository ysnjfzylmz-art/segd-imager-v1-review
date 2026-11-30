# Fixture Envanteri

`SYN-30-OPTIONAL`, Rev 3.0/8058 için genişletilmiş sayaçla 25 ek genel başlık, dört iz başlığı uzantısı, üretici başlığı ve iki farklı iz başlangıç zamanı içerir. Küçük dosya `tools/build_synthetic_fixtures.py` ile üretilebilir. Doğrudan sayaç, 255 iz başlığı uzantısı, göreli zaman ve bozuk sınırlar `tests/test_rev3_extensions.py` içinde ayrı sınanır.

Aynı test modülü bellekte üretilen 80 genel başlıklı, iki kanal setli Rev 3.0/8058 kaydını da sınar. Üç sismik dışı iz ile 680 sismik iz ayrılır. Sekiz sismik sayfada sıra, örnek değerleri, düzenleme bayrağı ve zaman bilgisi kontrol edilir.

**18 Ekim 2026 / M1-revision-infrastructure:** Güncel envanter altı sentetik dosyadır: 2.0/8058, 2.1/8058, 3.0/8058, 3.1/8058, 3.1/9058 ve özel Rev1/Aa. Yeni `SYN-20-MULTI`, R3 alan diyagramı/metniyle karşılaştırılan bağımsız literal builder'dan gelir. 2.1 GH2 byte19 blok numarası 02 yapıldığından SYN-21-MULTI hash'i yenilendi; diğer dört dosyanın hash'i değişmedi. Tarihsel beş/dört fixture açıklamaları aşağıdadır.

Ek in-memory sınır fixture'ları `tests/test_revision_fields.py` içindedir: iki byte GH2 expanded sayılarında 256 extended/1 external/256 trailer blok; geçersiz sıfır channel set ve base interval; unknown-size trailer. Bunlar binary manifest dosyası değildir; reader'dan bağımsız literal byte düzenekleriyle sınanır. Fixture'lar üretici veya gerçek saha kabulü sayılmaz.

**0.2.0 Aa güncellemesi:** Envanter beş sentetik örnektir. Yeni SYN-10-AA tek record, 36 iz, 1200 örnek/iz, 1 ms dt, 139/256 base-interval skew ve sıfır trace extension içerir; açık aa-rev1-8058 seçimi gerekir. Alttaki dört örnek 0.1.0dan korunur. Gerçek Aa dosyaları fixture/wheele alınmaz; data/local altında yerel kalır.

manifest.json dört sentetik SEG-D fixture içerir: raw 2.1/8058, 3.0/8058, 3.1/8058 ve 3.1/9058; her dosyada üç kayıt, 36 iz/kayıt, 1200 örnek/iz ve 2 ms dt vardır. Her kayıtta aynı bilinen dalgacık izleri kullanılır; bu bir jeolojik model veya saha stack benchmark'ı değildir. Hash/hak/kaynak bölüm/expected/test kayıtları manifesttedir. `python tools/build_synthetic_fixtures.py` literal independent builder ile üretir; SYN-31-BE ayrıca wheel içindeki `resources/demo.segd` olarak dağıtılır.

manifest.schema.json örnek metadata şemasıdır. Güncel testler hash ve gerekli metadata bağlantılarını kontrol eder; genel JSON Schema motoru çalıştırmaz. Gerçek saha/üretici verisi yoktur. Fixture varlığı tek başına revision-wide veya vendor doğrulaması değildir.

Küçük, yeniden dağıtımı yetkili sentetik byte örnekleri ileride burada tutulabilir. Yetkili saha örnekleri data/local veya harici salt okunur alandan referanslanır; haklar, hash, expected değer kaynağı ve gerçek/sentetik etiketi her zaman kaydedilir.
