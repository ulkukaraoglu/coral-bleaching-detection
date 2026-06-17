# ai-module

CoralDetect projesinin yapay zekâ katmanı.

## İçerik

- `data/` — Veri seti, `train/`, `val/`, `test/` alt klasörlerine ayrılmıştır.
  Her biri `bleached/` ve `healthy/` sınıf klasörlerini içerir.
- `models/` — Eğitilmiş modeller:
  - `EfficientNetB0_*_best.h5`
  - `MobileNetV2_*_best.h5`
  - `ResNet50_*_best.h5`
- `notebooks/coral-detect-code.ipynb` — Eğitim, değerlendirme ve görselleştirme.
- `arayuz.py` — Gradio tabanlı karşılaştırmalı model değerlendirme arayüzü.

## Çalıştırma

```bash
cd ai-module
python arayuz.py
```

`arayuz.py`, modelleri `models/` klasöründen göreli yolla yüklediği için
komutu **`ai-module/` dizini içinden** çalıştırın.

## Önemli Notlar

- **Ön işleme (preprocessing):** Modeller normalizasyonu (`Rescaling 1/255` +
  model-içi normalization) kendi grafiklerine gömülü olarak içerir. Bu yüzden
  arayüz modele **ham `[0,255]`** aralığında, sadece `224x224`'e boyutlandırılmış
  görüntü besler; dışarıda ek `preprocess_input` UYGULANMAZ.
- **Sınıf eşlemesi:** sigmoid çıktısı `>= 0.5` → `healthy`, `< 0.5` → `bleached`.
- **Model durumu:** MobileNetV2 ve ResNet50 ayrım yapabiliyor; EfficientNetB0
  modeli mevcut haliyle girdiden bağımsız sabit çıktı ürettiğinden güvenilir
  değildir (eğitimdeki çift-rescaling kaynaklı). Gerekirse yeniden eğitilmelidir.
