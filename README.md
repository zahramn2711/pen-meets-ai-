# Pen Meets AI

Handwritten character classification on the [EMNIST Balanced](https://www.nist.gov/itl/products-and-services/emnist-dataset) dataset. We compared three CNN architectures on 12 selected character classes chosen specifically for their visual similarity — to test where each model breaks down.

**Authors:** Zahra Mohammadinezhad, Farzaneh Mohseni
**Course:** Technologies for Multimodal data Representation and Archives,MSc Language Technologies and Digital Humanities, University of Turin

---

## Dataset

EMNIST Balanced — 131,600 grayscale images (28×28 pixels) across 47 classes: digits 0–9 and letter variants.

We selected 12 classes: `[0, 1, 12, 18, 21, 23, 24, 26, 30, 42, 43, 45]` and split them into three groups based on how visually similar they are:

| Group | Characters | Why it's hard |
|---|---|---|
| **Group 1** — Circular shapes | 0, C, O, Q | Nearly identical in handwritten form |
| **Group 2** — Straight-line confusion | 1, I, L | Classic OCR problem — same stroke styles |
| **Group 3** — Curved and slanted | N, U, r, and others | More distinguishable, but still share visual features |

---

## Models

**Simple CNN** — baseline model with 2 conv layers, max pooling, and 1 dense layer. No regularization. Trained for 25 epochs with Adam.

**Optimized CNN** — same structure extended with BatchNormalization, L2 regularization (0.0001), Dropout (0.3), early stopping, and a learning rate schedule that drops by 5% per epoch after epoch 10. Required two rounds of hyperparameter tuning — the first pass over-regularized and stopped at epoch 1.

**EfficientNetB0** — transfer learning from ImageNet weights. Images resized to 32×32 and repeated across 3 channels to match the expected input format. Two-phase training:
- Phase 1: base frozen, only top layers trained (AdamW, lr=1e-4, 25 epochs)
- Phase 2: full model unfrozen and fine-tuned (AdamW, lr=1e-5, up to 20 epochs)

Data augmentation applied in both phases (rotation ±10°, shifts, zoom).

---

## Results

| Model | Accuracy | Notes |
|---|---|---|
| Simple CNN | **83%** | Clean baseline; overfitting after epoch 15 |
| Optimized CNN | **84%** | Best overall; mild overfitting only |
| EfficientNetB0 | **81%** | Strong after fine-tuning; underperformed on Groups 1 & 2 |

All three models struggled with the same characters: **0 vs O** (Group 1) and **1 vs I vs L** (Group 2), with F1 scores below 0.70 on those classes. Group 3 was handled well across the board.

**Why EfficientNet came last:** It was pre-trained on ImageNet (real-world photos), not handwritten characters. Resizing EMNIST images from 28×28 to 32×32 introduced distortion. As the smallest variant in the EfficientNet family (B0), it also has less capacity than expected. It recovered significantly during fine-tuning but couldn't overcome these constraints.

**Winner: Optimized CNN.** It hit the best balance between learning capacity and regularization for this dataset.

For full classification reports, confusion matrices, and training curves, see the notebooks.

---

## Repo contents

| File | Description |
|---|---|
| `simple_cnn.py` | Trains Simple CNN and Optimized CNN, evaluates both, saves plots |
| `efficientnet_model.py` | Trains EfficientNetB0 with frozen base then fine-tuning |
| `Final.ipynb` | Original Colab notebook with full outputs for CNN experiments |
| `EfficienctNet.ipynb` | Original Colab notebook with full outputs for EfficientNet |

Outputs (model checkpoints, confusion matrices, training curves) go into `outputs/` when running locally.

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/pen-meets-ai.git
cd pen-meets-ai
pip install -r requirements.txt
```

**Run CNN experiments:**
```bash
python simple_cnn.py
```

**Run EfficientNet:**
```bash
python efficientnet_model.py
```

Models save to `outputs/models/`. Plots save to `outputs/`.

> The notebooks were written in Google Colab and contain the original training outputs with charts. To run them in Colab, mount your Drive and update the save paths.
