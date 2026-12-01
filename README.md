# Pneumonia Classification Using a Customized CNN

Binary chest X-ray classification (**Normal** vs **Pneumonia**) with a CNN trained from scratch on a
limited dataset (~300 images), served through a Gradio web app and deployed on Hugging Face Spaces.

**Student:** Mervan Yavuz (55961)
**Live demo:** https://huggingface.co/spaces/mervan1313/pneumonia-cnn

## Files

| File | Content |
|---|---|
| `Pneumonia_CNN_Lab.ipynb` | Data loading, patient-level split, preprocessing, augmentation, CNN, training, evaluation, efficiency metrics, Gradio app |
| `app.py` | Gradio application (upload → preview → classify → probabilities → clear) |
| `index.html`, `weights.bin` | Hugging Face Static Space version (same trained weights, in-browser inference) |
| `pneumonia_cnn.keras` | Trained model (inference-only) |
| `requirements.txt` | Dependencies for Hugging Face Spaces |
| `training_curves.png`, `confusion_matrix.png`, `results.json` | Results |

## Method

- **Data:** Kaggle Chest X-ray Pneumonia, balanced subset (150 images per class), split 70/15/15 **by patient**
  (no patient appears in more than one split). Split done before augmentation.
- **Preprocessing:** grayscale, 128×128, pixels scaled to [0, 1].
- **Augmentation (train only):** rotation ±5%, zoom 10%, translation 5%, contrast 10%. No horizontal flip
  (anatomically unrealistic for chest X-rays).
- **Architecture:** 3 × [Conv 3×3 (32/64/128) → BatchNorm → ReLU → MaxPool 2×2] → Flatten → Dropout 0.5 →
  Dense 128 ReLU → Dense 1 Sigmoid. ~4.3 M parameters.
- **Training:** Adam (lr 0.001), binary cross-entropy, batch 16, up to 10 epochs, EarlyStopping +
  ReduceLROnPlateau on validation loss.

## Results (test set, positive class = Pneumonia)

| Metric | Value |
|---|---|
| Accuracy | … |
| Precision | … |
| Recall / Sensitivity | … |
| Specificity | … |
| F1-score | … |
| Training time | … s |
| Model size | … MB |
| Inference time / image | … ms (batch 1, mean of 100 runs, Colab …) |

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

## Disclaimer

Academic and research use only. The model is not clinically validated and must not be used to diagnose,
treat or guide medical decisions. Upload only non-identifiable images.
