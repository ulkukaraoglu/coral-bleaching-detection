# CoralDetect

## Proje Tanımı

CoralDetect, mercan resiflerinin sağlık durumunu otomatik olarak tespit eden bir
derin öğrenme projesidir. Yüklenen bir mercan görüntüsünün **healthy (sağlıklı)**
mı yoksa **bleached (ağarmış / ölü)** mı olduğunu ikili (binary) sınıflandırma ile
belirler.

İklim değişikliği ve okyanus sıcaklıklarındaki artış nedeniyle mercan ağarması
(coral bleaching) giderek yaygınlaşmaktadır. Bu proje, görüntüler üzerinden hızlı
ve tutarlı bir ön değerlendirme yaparak izleme çalışmalarını desteklemeyi amaçlar.

Proje, transfer learning yaklaşımıyla eğitilmiş üç farklı modeli (EfficientNetB0,
MobileNetV2, ResNet50) içerir ve bunları tek bir görüntü üzerinde karşılaştırmalı
olarak değerlendirebilen bir arayüz sunar.

## Kullanılan Teknolojiler

| Alan | Teknoloji |
|------|-----------|
| Dil | Python 3.12 |
| Derin Öğrenme | TensorFlow / Keras |
| Modeller | EfficientNetB0, MobileNetV2, ResNet50 (transfer learning) |
| Arayüz | Gradio |
| Görüntü İşleme | Pillow (PIL), NumPy |
| Değerlendirme | scikit-learn, Matplotlib, Seaborn |
| Geliştirme Ortamı | Jupyter Notebook (Kaggle) |

## Sistem Mimarisi

Proje, görüntünün tahmine dönüşene kadar izlediği akış aşağıdaki gibidir:

```
                ┌──────────────────────────────┐
                │   Kullanıcı (Gradio Arayüzü)  │
                │        arayuz.py              │
                └───────────────┬──────────────┘
                                │ görüntü yükle + model seç
                                ▼
                ┌──────────────────────────────┐
                │   Ön İşleme (Preprocessing)   │
                │   • 224x224 yeniden boyutlama │
                │   • ham [0,255] (normalizasyon│
                │     model grafiğine gömülü)   │
                └───────────────┬──────────────┘
                                ▼
                ┌──────────────────────────────┐
                │     Eğitilmiş Model(ler)      │
                │  EfficientNetB0 / MobileNetV2 │
                │         / ResNet50 (.h5)      │
                └───────────────┬──────────────┘
                                ▼
                ┌──────────────────────────────┐
                │   Çıktı: sigmoid olasılığı    │
                │   >= 0.5 → healthy            │
                │   <  0.5 → bleached           │
                │   + güven oranı (%)           │
                └──────────────────────────────┘
```

### Dizin Yapısı

```
CoralDetect/
├── ai-module/       # Yapay zekâ modülü (model, eğitim, çıkarım)
│   ├── data/        # Veri seti (repoda yok — aşağıdaki linkten indirilir)
│   ├── models/      # Eğitilmiş modeller (.h5)
│   ├── notebooks/   # Eğitim ve değerlendirme notebook'u
│   ├── arayuz.py    # Gradio karşılaştırmalı değerlendirme arayüzü
│   └── README.md
├── docs/            # Proje dokümantasyonu
└── README.md
```

- **ai-module/** — Modellerin eğitildiği, kaydedildiği ve çıkarım yapıldığı çekirdek
  yapay zekâ katmanı. Detaylar için `ai-module/README.md`.
- **docs/** — Kullanım ve geliştirme dokümanları.

## Veri Seti

Veri seti, depo boyutunu küçük tutmak için repoya dâhil **edilmemiştir**. Modelleri
yeniden eğitmek veya değerlendirmek isterseniz veri setini aşağıdaki bağlantıdan
indirip `ai-module/data/` klasörüne aşağıdaki yapıda yerleştirin:

**Veri Seti Bağlantısı:** https://www.kaggle.com/datasets/emineger/coral-dataset

```
ai-module/data/
├── train/
│   ├── bleached/
│   └── healthy/
├── val/
│   ├── bleached/
│   └── healthy/
└── test/
    ├── bleached/
    └── healthy/
```

> Not: Demo (`arayuz.py`) için veri setine gerek yoktur; yalnızca model dosyaları
> (`ai-module/models/`) yeterlidir. Veri seti sadece eğitim/değerlendirme içindir.

## Kurulum Talimatı

1. Depoyu/klasörü edinin ve proje köküne geçin:

```bash
cd CoralDetect
```

2. (Önerilir) Bir sanal ortam oluşturup etkinleştirin:

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

3. Gerekli paketleri kurun:

```bash
pip install tensorflow gradio pillow numpy scikit-learn matplotlib seaborn
```

4. Eğitilmiş modellerin `ai-module/models/` altında bulunduğundan emin olun:

```
ai-module/models/
├── EfficientNetB0_*_best.h5
├── MobileNetV2_*_best.h5
└── ResNet50_*_best.h5
```

## Demo Açıklaması

Karşılaştırmalı değerlendirme arayüzünü başlatmak için:

```bash
cd ai-module
python arayuz.py
```

Komut çalıştığında Gradio yerel bir web sunucusu açar (varsayılan
`http://127.0.0.1:7860`). Arayüzde:

1. **Görüntü yükleyin** — bir mercan fotoğrafı seçin.
2. **Model seçin** — açılır menüden:
   - `EfficientNet`
   - `MobileNet`
   - `ResNet`
   - `Tüm Modelleri Karşılaştır` (üç modeli aynı anda çalıştırır)
3. **Tahmin Et** butonuna basın.

Çıktı olarak tahmin edilen sınıf (`healthy` / `bleached`) ve modelin güven oranı
(%) gösterilir. Karşılaştırma modunda üç modelin sonuçları yan yana bir tabloda ve
bir **çoğunluk kararı** ile birlikte sunulur.

> **Not:** MobileNetV2 ve ResNet50 modelleri sınıf ayrımı yapabilmektedir.
> EfficientNetB0 modeli mevcut haliyle girdiden bağımsız sabit çıktı ürettiğinden
> güvenilir değildir (eğitimdeki çift-rescaling kaynaklı) ve gerekirse yeniden
> eğitilmelidir. Ayrıntılar için `ai-module/README.md`.
