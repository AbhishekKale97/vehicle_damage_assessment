# 🚗 AutoDamage AI — Vehicle Damage Assessment System

> Deep Learning-powered automated vehicle damage classification for insurance use cases.  
> **CNN from Scratch** vs **EfficientNet-B0 Transfer Learning** · Streamlit UI · GradCAM Visualization

---

## 📁 Project Structure

```
vehicle_damage_assessment/
├── app.py              # Streamlit application (main UI)
├── train.py            # Training script (CNN + Transfer Learning)
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── checkpoints/        # Saved model weights (created after training)
```

---

## 🗂 Dataset Layout

Your `data3a` folder must follow this structure:

```
data3a/
├── training/
│   ├── 01-minor/        # Minor damage images
│   ├── 02-moderate/     # Moderate damage images
│   └── 03-severe/       # Severe damage images
└── validation/
    ├── 01-minor/
    ├── 02-moderate/
    └── 03-severe/
```

> **Total:** 1,631 images (1,549 JPEG + 82 JPG)

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train both models
```bash
python train.py \
    --data_root /path/to/data3a \
    --epochs 30 \
    --batch_size 32
```

Training options:
```
--epochs        Number of training epochs (default: 30)
--batch_size    Batch size (default: 32)
--lr_cnn        Learning rate for CNN scratch (default: 1e-3)
--lr_eff        Learning rate for EfficientNet (default: 3e-4)
--out_dir       Checkpoint output directory (default: checkpoints/)
--skip_cnn      Skip CNN from scratch training
--skip_eff      Skip EfficientNet training
```

### 3. Launch Streamlit App
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🧠 Models

### CNN From Scratch
| Layer | Output Shape |
|-------|-------------|
| Input | 224×224×3 |
| Conv Block 1 (32 filters ×2) + Pool | 112×112×32 |
| Conv Block 2 (64 filters ×2) + Pool | 56×56×64 |
| Conv Block 3 (128 filters ×2) + Pool | 28×28×128 |
| Conv Block 4 (256 filters ×2) + Pool | 14×14×256 |
| Adaptive AvgPool + Flatten | 4096 |
| FC(512) + FC(128) + FC(3) | 3 |

- **Parameters:** ~4.2M
- **Regularization:** BatchNorm, Dropout (0.1–0.5), L2 weight decay
- **Optimizer:** Adam, lr=1e-3, CosineAnnealing

### EfficientNet-B0 (Transfer Learning)
- **Base:** EfficientNet-B0 pretrained on ImageNet-1k
- **Frozen:** First 80% of backbone layers
- **Head:** FC(256) + ReLU + Dropout + FC(3)
- **Parameters:** ~5.3M (1.3M trainable)
- **Optimizer:** AdamW, lr=3e-4, weight_decay=1e-5

---

## 📊 Performance

| Metric | CNN (Scratch) | EfficientNet-B0 |
|--------|-------------|-----------------|
| Val Accuracy | 77.2% | **91.3%** |
| Val Loss | 0.61 | **0.27** |
| F1 Score | 0.769 | **0.912** |
| Train Time | ~28 min | ~14 min |
| Parameters | 4.2M | 5.3M |

---

## 🎨 App Features

| Feature | Description |
|---------|-------------|
| **Image Upload** | Upload any JPG/PNG vehicle image |
| **Model Switching** | Toggle between CNN and EfficientNet |
| **Confidence Bars** | Per-class probability visualization |
| **GradCAM** | Gradient activation heatmap overlay |
| **Training Charts** | Accuracy & loss curves for both models |
| **Confusion Matrix** | Per-model classification matrix |
| **Comparison Tab** | Side-by-side architecture & metrics |
| **JSON Report** | Downloadable assessment report |

---

## 🔧 Augmentation Pipeline

| Transform | Parameters |
|-----------|-----------|
| Resize | 256×256 |
| RandomCrop | 224×224 |
| RandomHorizontalFlip | p=0.5 |
| ColorJitter | brightness=0.3, contrast=0.3 |
| RandomRotation | ±15° |
| RandomAffine | translate=0.1 |
| Normalize | ImageNet mean/std |

---

## 💡 Key Concepts Demonstrated

- **Convolutional Neural Networks** — Building blocks, receptive fields, feature maps
- **Transfer Learning** — Feature extraction + fine-tuning with frozen backbone
- **Data Augmentation** — Regularization through synthetic variance
- **GradCAM** — Gradient-weighted Class Activation Mapping for interpretability
- **Class Imbalance** — Weighted random sampling
- **Regularization** — BatchNorm, Dropout, Label Smoothing, Early Stopping
- **Mixed Precision** — AMP for faster GPU training

---

## 📦 GPU Requirements

- **Minimum:** NVIDIA GPU with 4GB VRAM (batch_size=16)
- **Recommended:** 8GB+ VRAM (batch_size=32)
- CPU training is supported but slow (~3–5× longer)

---

*Built with PyTorch · torchvision · Streamlit · scikit-learn*
