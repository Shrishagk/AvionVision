# Comparative Study of Three Deep Learning Architectures for AvianVision

## 1. Objective & Scope

This study compares three deep learning architectures for fine-grained bird species classification across **20 species** from the **CUB-200-2011** dataset:

1. **EfficientNetB0** (Transfer Learning + Fine-Tuning — Primary Model)
2. **MobileNetV2** (Lightweight Transfer Learning + Fine-Tuning)
3. **Custom CNN** (3-Block Convolutional Baseline Trained from Scratch)

All three models share an identical data contract ([`src/data_pipeline.py`](../src/data_pipeline.py)):
- **Training split:** 480 images (24 per class), augmented with random horizontal flip, rotation (`0.05`), zoom (`0.10`), and contrast (`0.10`).
- **Validation split:** 120 images (6 per class), unaugmented.
- **Test split:** 600 images (30 per class), unaugmented and held out strictly for final evaluation.
- **Input resolution:** `224 × 224 × 3` RGB images in `[0, 255]`, with architecture-specific normalization embedded inside each model.

---

## 2. Architectural Comparison

| Aspect | EfficientNetB0 | MobileNetV2 | Custom CNN |
|---|---|---|---|
| **Training Paradigm** | ImageNet Transfer Learning + Fine-Tuning | ImageNet Transfer Learning + Fine-Tuning | Trained from Scratch |
| **Core Building Block** | MBConv + Squeeze-and-Excitation (compound scaling) | Inverted Residuals + Depthwise Separable Convolutions | Standard `Conv2D (3×3)` + `BatchNorm` + `ReLU` + `MaxPool` |
| **In-Model Preprocessing** | Built-in EfficientNet scaling (`[0, 255]`) | `Rescaling(1/127.5, offset=-1.0)` (`[-1, 1]`) | `Rescaling(1/255.0)` (`[0, 1]`) |
| **Classification Head** | `GAP` → `Dropout(0.30)` → `Dense(20, softmax)` | `GAP` → `Dropout(0.30)` → `Dense(20, softmax)` | `GAP` → `Dropout(0.40)` → `Dense(20, softmax)` |
| **Stage 1 (Frozen / Scratch)** | 20 epochs, Adam `1e-3` | 20 epochs, Adam `1e-3` | 30 epochs, Adam `1e-3` |
| **Stage 2 (Fine-Tuning)** | Last 30 layers unfrozen (BN frozen), 15 epochs, Adam `1e-5` | Last 30 layers unfrozen (BN frozen), 15 epochs, Adam `1e-5` | N/A |
| **Saved Checkpoint** | `models/efficientnet_finetuned_best.keras` (`27.87 MB`) | `models/mobilenetv2_finetuned_best.keras` (`21.00 MB`) | `models/custom_cnn_best.keras` (`1.18 MB`) |

---

## 3. Evaluation Methodology

Evaluation is standardized in [`src/compare_models.py`](../src/compare_models.py) and visualization in [`src/visualize_comparison.py`](../src/visualize_comparison.py):

- **Classification Metrics:** Accuracy, Macro Precision, Macro Recall, Macro F1-Score, Weighted F1-Score, per-class precision/recall/F1, and 20×20 Confusion Matrices.
- **Resource & Efficiency Metrics:** Saved `.keras` model size (MB), total & trainable parameter counts, batch inference latency (ms/image), throughput (images/sec), and single-image inference latency (ms/image) after warmup.
- **Visualizations Generated (`reports/figures/`):**
  - `classification_metrics_comparison.png` — Grouped bar chart of Accuracy, Macro Precision, Macro Recall, and Macro F1.
  - `efficiency_tradeoff.png` — Accuracy vs. Inference Latency bubble chart (bubble size = Model Size) and Storage Footprint bar chart.
  - `training_curves_comparison.png` — Combined training/validation accuracy and loss curves across epochs.
  - `confusion_matrices_comparison.png` — Row-normalized 20-class confusion matrices.

---

## 4. Quantitative Results (Held-Out Test Split — 600 Images, 20 Classes)

Evaluated via `python src/compare_models.py --split test` on CPU (`TensorFlow 2.22.0`).

| Architecture | Accuracy | Macro Precision | Macro Recall | Macro F1 | Model Size (MB) | Total Params | Batch Latency (ms/img) | Throughput (img/s) | Training Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EfficientNetB0** | **84.83%** | **85.51%** | **84.83%** | **84.94%** | 27.866 | 4,075,191 | 27.505 | 36.36 | *Prior run* |
| **MobileNetV2** | 78.00% | 79.40% | 78.00% | 78.18% | 20.998 | 2,283,604 | 23.492 | 42.57 | 249.52 |
| **Custom CNN** | 5.00% | 3.04% | 5.00% | 1.13% | **1.176** | **96,500** | **13.800** | **72.46** | 174.26 |

### Visualizations

- ![Classification Metrics Comparison](figures/classification_metrics_comparison.png)
- ![Efficiency Trade-Off](figures/efficiency_tradeoff.png)
- ![Training Curves Comparison](figures/training_curves_comparison.png)
- ![Confusion Matrices Comparison](figures/confusion_matrices_comparison.png)

---

## 5. Reproducing Training, Evaluation, and Visualizations

```powershell
# 1. Train MobileNetV2 (frozen + fine-tuned)
python src/train_mobilenetv2.py

# 2. Train Custom CNN baseline
python src/train_custom_cnn.py

# 3. Evaluate all 3 architectures on the held-out test set & generate plots
python src/compare_models.py --split test

# 4. (Optional) Regenerate plots from saved CSVs
python src/visualize_comparison.py
```

---

## 6. Comparative Analysis & Key Findings

- **EfficientNetB0 (Best Classification Quality):** Achieved **84.83% test accuracy** and **84.94% Macro F1** across the 20 bird species, outperforming MobileNetV2 by **+6.83 percentage points** in accuracy. Compound scaling and Squeeze-and-Excitation channel attention preserve fine-grained plumage, beak, and head-pattern cues at the cost of a larger footprint (`27.866 MB`, `4.08M` parameters) and slightly slower batch inference (`27.505 ms/img`).
- **MobileNetV2 (Lightweight Transfer Learning Trade-Off):** Achieved **78.00% test accuracy** and **78.18% Macro F1** with **44% fewer parameters** (`2.28M` vs `4.08M`), **24.6% smaller saved model size** (`20.998 MB` vs `27.866 MB`), and **14.6% faster batch inference** (`23.492 ms/img`, `42.57 img/s`). Best validation accuracy reached `77.50%` during frozen-backbone + fine-tuning training (`249.52s` total).
- **Custom CNN (Scratch Baseline):** Achieved **5.00% test accuracy** and **1.13% Macro F1** (equivalent to random-chance baseline across 20 classes, with `7.50%` best validation accuracy before early stopping at epoch 7). Despite being the smallest (`1.176 MB`, `96,500` parameters) and fastest in batch throughput (`13.800 ms/img`, `72.46 img/s`), training from scratch on only **480 training images (24 per species)** is insufficient for fine-grained avian classification, confirming the necessity of ImageNet transfer learning.
