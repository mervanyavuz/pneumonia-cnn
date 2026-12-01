import numpy as np
import gradio as gr
from PIL import Image
from tensorflow import keras

IMG_SIZE = 128
CLASS_NAMES = ["Normal", "Pneumonia"]
model = keras.models.load_model("pneumonia_cnn.keras")

def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return (np.asarray(img, dtype=np.float32) / 255.0)[None, ..., None]

def classify(img):
    if img is None:
        return "Please upload a chest X-ray image first.", None
    p = float(model.predict(preprocess(img), verbose=0)[0, 0])   # P(Pneumonia)
    label = CLASS_NAMES[int(p >= 0.5)]
    return f"Predicted category: {label}", {"Normal": 1 - p, "Pneumonia": p}

with gr.Blocks(title="Pneumonia Classification - Customized CNN") as demo:
    gr.Markdown(
        "# Pneumonia Classification from Chest X-rays\n"
        "A customized CNN (trained from scratch on a limited chest X-ray dataset) that classifies "
        "an uploaded image as **Normal** or **Pneumonia** and shows class-wise probability scores."
    )
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Upload chest X-ray (JPG, JPEG, PNG)",
                             sources=["upload"], image_mode="RGB", height=320)
            with gr.Row():
                btn = gr.Button("Classify Image", variant="primary")
                clear = gr.ClearButton(value="Clear / Reset")
        with gr.Column():
            pred = gr.Textbox(label="Prediction", interactive=False)
            probs = gr.Label(label="Class-wise probability scores", num_top_classes=2)
    clear.add([image, pred, probs])
    btn.click(classify, inputs=image, outputs=[pred, probs])
    gr.Markdown(
        "**Disclaimer:** This application is for academic and research use only. It is **not** a medical "
        "diagnostic tool, is not clinically validated and must not be used to diagnose, treat or guide "
        "medical decisions. Upload only non-identifiable images."
    )

if __name__ == "__main__":
    demo.launch()
