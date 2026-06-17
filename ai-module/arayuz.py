"""
Karşılaştırmalı Model Değerlendirme Arayüzü (Comparative Evaluation UI)
=======================================================================

Mercan resifi sağlık tespiti için Gradio tabanlı arayüz.
Kullanıcı bir görüntü yükler, bir model seçer (veya hepsini karşılaştırır)
ve tahmin edilen sınıf ile güven oranını (%) görür.

Sınıflar:
    bleached (ağarmış / ölü)  -> sigmoid çıktısı < 0.5
    healthy  (sağlıklı)       -> sigmoid çıktısı >= 0.5

ÖNEMLİ NOT (preprocessing):
    Eğitimde kullanılan modellerde (build_transfer_model) augmentation ve
    model-spesifik `preprocess_input` katmanları doğrudan modelin grafiğinin
    İÇİNE gömülüdür. Bu yüzden burada modele HAM [0, 255] aralığında, sadece
    224x224'e yeniden boyutlandırılmış görüntü besliyoruz. Dışarıda ayrıca
    preprocess_input UYGULAMIYORUZ; aksi halde çift normalizasyon olur ve
    tahminler bozulur.
"""

import os

import numpy as np
import gradio as gr
import tensorflow as tf

# ---------------------------------------------------------------------------
# Sabitler ve model yolları
# ---------------------------------------------------------------------------
MODEL_DIR = "models"
IMG_SIZE = (224, 224)

# image_dataset_from_directory etiketleri alfabetik atar:
#   index 0 -> bleached, index 1 -> healthy
CLASS_NAMES = ["bleached", "healthy"]

# Dropdown'da görünen ad  ->  models/ klasöründeki dosya adı
MODEL_FILES = {
    "EfficientNet": "EfficientNetB0_1781715530_best.h5",
    "MobileNet": "MobileNetV2_1781715669_best.h5",
    "ResNet": "ResNet50_1781715597_best.h5",
}

COMPARE_LABEL = "Tüm Modelleri Karşılaştır"
DROPDOWN_CHOICES = ["EfficientNet", "MobileNet", "ResNet", COMPARE_LABEL]

# Yüklenen modeller burada önbelleğe alınır (her tahminde tekrar yüklenmesin)
_LOADED_MODELS = {}


# ---------------------------------------------------------------------------
# Yardımcı fonksiyonlar
# ---------------------------------------------------------------------------
def load_model(model_key):
    """İlgili .h5 modelini yükler ve önbelleğe alır."""
    if model_key in _LOADED_MODELS:
        return _LOADED_MODELS[model_key]

    model_path = os.path.join(MODEL_DIR, MODEL_FILES[model_key])
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

    # safe_mode=False: preprocess_input gibi gömülü TF op katmanlarını yükleyebilmek için
    model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)
    _LOADED_MODELS[model_key] = model
    return model


def preprocess_image(image):
    """
    Gradio'dan gelen RGB numpy görüntüsünü modele uygun hale getirir.
    Sadece 224x224'e boyutlandırır ve float32'ye çevirir; [0,255] aralığı korunur
    çünkü asıl preprocessing modelin içinde gömülüdür.
    """
    img = tf.image.resize(image, IMG_SIZE)        # bilinear (eğitimle aynı)
    img = tf.cast(img, tf.float32)                # değerler [0, 255] aralığında kalır
    batch = tf.expand_dims(img, axis=0).numpy()   # (1, 224, 224, 3)
    return batch


def predict_with_model(model_key, batch):
    """Tek bir modelle tahmin yapar, sonuç sözlüğü döndürür."""
    model = load_model(model_key)
    prob_healthy = float(model.predict(batch, verbose=0).ravel()[0])

    predicted_class = "healthy" if prob_healthy >= 0.5 else "bleached"
    confidence = prob_healthy if prob_healthy >= 0.5 else (1.0 - prob_healthy)

    return {
        "model": model_key,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "healthy_prob": prob_healthy,
        "bleached_prob": 1.0 - prob_healthy,
    }


def format_single_result(res):
    """Tek model sonucunu okunabilir markdown metnine dönüştürür."""
    emoji = "🟢" if res["predicted_class"] == "healthy" else "🔴"
    return (
        f"### {emoji} Sonuç — {res['model']}\n\n"
        f"**Tahmin Edilen Sınıf:** `{res['predicted_class'].upper()}`\n\n"
        f"**Güven Oranı:** **%{res['confidence'] * 100:.2f}**\n\n"
        f"| Sınıf | Olasılık |\n"
        f"|-------|----------|\n"
        f"| Bleached (ağarmış) | %{res['bleached_prob'] * 100:.2f} |\n"
        f"| Healthy (sağlıklı) | %{res['healthy_prob'] * 100:.2f} |\n"
    )


def format_comparison_result(results):
    """Birden fazla modelin sonuçlarını yan yana bir tabloda gösterir."""
    header = (
        "### 📊 Model Karşılaştırması\n\n"
        "| Model | Tahmin | Güven | Bleached | Healthy |\n"
        "|-------|--------|-------|----------|---------|\n"
    )
    rows = ""
    for res in results:
        emoji = "🟢" if res["predicted_class"] == "healthy" else "🔴"
        rows += (
            f"| {res['model']} "
            f"| {emoji} {res['predicted_class'].upper()} "
            f"| %{res['confidence'] * 100:.2f} "
            f"| %{res['bleached_prob'] * 100:.2f} "
            f"| %{res['healthy_prob'] * 100:.2f} |\n"
        )

    # Çoğunluk oyu (ek bilgi)
    healthy_votes = sum(1 for r in results if r["predicted_class"] == "healthy")
    bleached_votes = len(results) - healthy_votes
    majority = "HEALTHY" if healthy_votes > bleached_votes else "BLEACHED"
    summary = (
        f"\n**Çoğunluk Kararı:** `{majority}` "
        f"({healthy_votes} healthy / {bleached_votes} bleached)\n"
    )

    return header + rows + summary


# ---------------------------------------------------------------------------
# Gradio ana callback
# ---------------------------------------------------------------------------
def run_prediction(image, mode):
    """Arayüzden tetiklenen ana fonksiyon."""
    if image is None:
        return "⚠️ Lütfen önce bir görüntü yükleyin."

    try:
        batch = preprocess_image(image)

        if mode == COMPARE_LABEL:
            results = [predict_with_model(key, batch) for key in MODEL_FILES.keys()]
            return format_comparison_result(results)
        else:
            res = predict_with_model(mode, batch)
            return format_single_result(res)

    except FileNotFoundError as e:
        return f"❌ {e}"
    except Exception as e:  # noqa: BLE001
        return f"❌ Beklenmeyen hata: {e}"


# ---------------------------------------------------------------------------
# Arayüz tanımı
# ---------------------------------------------------------------------------
def build_interface():
    with gr.Blocks(title="Mercan Resifi Sağlık Tespiti") as demo:
        gr.Markdown(
            "# 🪸 Karşılaştırmalı Model Değerlendirme Arayüzü\n"
            "Bir mercan görüntüsü yükleyin, model seçin ve tahmini görün. "
            "Modeller görüntünün **healthy (sağlıklı)** mı yoksa "
            "**bleached (ağarmış)** mı olduğunu tahmin eder."
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="numpy",
                    label="Mercan Görüntüsü",
                    image_mode="RGB",
                )
                model_dropdown = gr.Dropdown(
                    choices=DROPDOWN_CHOICES,
                    value="EfficientNet",
                    label="Model Seçimi",
                )
                predict_btn = gr.Button("Tahmin Et", variant="primary")

            with gr.Column(scale=1):
                output_md = gr.Markdown(label="Sonuç")

        predict_btn.click(
            fn=run_prediction,
            inputs=[image_input, model_dropdown],
            outputs=output_md,
        )

    return demo


if __name__ == "__main__":
    app = build_interface()
    app.launch()
