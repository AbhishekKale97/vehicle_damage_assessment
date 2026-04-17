"""
train.py — Vehicle Damage Assessment: Training Script
Trains both CNN (from scratch) and EfficientNet-B0 (Transfer Learning) models.

Usage:
    python train.py --data_root /path/to/data3a --epochs 30 --batch_size 32
"""

import os
import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ─── Model imports (same as app.py) ─────────────────────────────────────────
class VehicleCNN(nn.Module):
    def __init__(self, num_classes=3, dropout_rate=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2,2), nn.Dropout2d(0.1),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2,2), nn.Dropout2d(0.2),
            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2,2), nn.Dropout2d(0.3),
            nn.Conv2d(128,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2,2), nn.Dropout2d(0.3),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4,4)), nn.Flatten(),
            nn.Linear(256*4*4, 512), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Dropout(dropout_rate*0.5),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.classifier(self.features(x))


class TransferModel(nn.Module):
    def __init__(self, num_classes=3, freeze_base=True, dropout_rate=0.4):
        super().__init__()
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        base = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        if freeze_base:
            params = list(base.parameters())
            for p in params[:-20]: p.requires_grad = False
        self.features = base.features
        self.avgpool = base.avgpool
        in_f = base.classifier[1].in_features
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_f, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate*0.5),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ─── Transforms ──────────────────────────────────────────────────────────────
TRAIN_TF = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

VAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# ─── Dataset ─────────────────────────────────────────────────────────────────
def build_dataloaders(data_root, batch_size=32, val_split=0.2, num_workers=4):
    """
    Expects data_root/training/{01-minor,02-moderate,03-severe}
                  data_root/validation/{01-minor,02-moderate,03-severe}
    """
    train_dir = os.path.join(data_root, "training")
    val_dir   = os.path.join(data_root, "validation")

    assert os.path.isdir(train_dir), f"Training dir not found: {train_dir}"
    assert os.path.isdir(val_dir),   f"Validation dir not found: {val_dir}"

    train_ds = datasets.ImageFolder(train_dir, transform=TRAIN_TF)
    val_ds   = datasets.ImageFolder(val_dir,   transform=VAL_TF)

    # Weighted sampler for class imbalance
    class_counts = np.bincount([s[1] for s in train_ds.samples])
    weights = 1.0 / class_counts
    sample_weights = [weights[s[1]] for s in train_ds.samples]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    print(f"[Dataset] Train: {len(train_ds)} | Val: {len(val_ds)}")
    print(f"[Dataset] Classes: {train_ds.classes}")
    print(f"[Dataset] Class distribution (train): {dict(zip(train_ds.classes, class_counts))}")
    return train_loader, val_loader, train_ds.classes


# ─── Training Loop ───────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    running_loss, correct, total = 0., 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        if scaler:
            with torch.cuda.amp.autocast():
                out = model(imgs)
                loss = criterion(out, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0., 0, 0
    all_preds, all_labels = [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        loss = criterion(out, labels)
        running_loss += loss.item() * imgs.size(0)
        preds = out.argmax(1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return running_loss / total, correct / total, all_preds, all_labels


def train_model(model, model_name, train_loader, val_loader, class_names,
                epochs=30, lr=1e-3, weight_decay=1e-4, patience=7,
                out_dir="checkpoints", device=None):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Training: {model_name}  |  Device: {device}")
    print(f"{'='*60}")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    os.makedirs(out_dir, exist_ok=True)
    best_val_acc = 0.
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        va_loss, va_acc, preds, labels = validate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        elapsed = time.time() - t0
        print(f"  Epoch {epoch:02d}/{epochs}  "
              f"| train_loss={tr_loss:.4f} acc={tr_acc*100:.2f}%  "
              f"| val_loss={va_loss:.4f} acc={va_acc*100:.2f}%  "
              f"| lr={scheduler.get_last_lr()[0]:.2e}  "
              f"| {elapsed:.1f}s")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            patience_counter = 0
            ckpt_path = os.path.join(out_dir, f"{model_name.replace(' ', '_')}_best.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": va_acc,
                "val_loss": va_loss,
                "class_names": class_names,
            }, ckpt_path)
            print(f"    ✔ Saved best checkpoint → {ckpt_path}  (val_acc={va_acc*100:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    ✘ Early stopping at epoch {epoch}")
                break

    # Final evaluation
    print(f"\n{'─'*60}")
    print(f"  Final Evaluation: {model_name}")
    _, _, final_preds, final_labels = validate(model, val_loader, criterion, device)
    print(classification_report(final_labels, final_preds, target_names=class_names))
    print(f"  Confusion Matrix:\n{confusion_matrix(final_labels, final_preds)}")
    print(f"  Best Val Accuracy: {best_val_acc*100:.2f}%")

    # Save history
    hist_path = os.path.join(out_dir, f"{model_name.replace(' ', '_')}_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    return history, best_val_acc


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Vehicle Damage Assessment Training")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Path to data3a directory containing training/ and validation/")
    parser.add_argument("--epochs",     type=int,   default=30)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--lr_cnn",     type=float, default=1e-3)
    parser.add_argument("--lr_eff",     type=float, default=3e-4)
    parser.add_argument("--out_dir",    type=str,   default="checkpoints")
    parser.add_argument("--skip_cnn",   action="store_true", help="Skip CNN from scratch")
    parser.add_argument("--skip_eff",   action="store_true", help="Skip EfficientNet")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, class_names = build_dataloaders(
        args.data_root, batch_size=args.batch_size
    )

    all_histories = {}

    # ── CNN from Scratch ──
    if not args.skip_cnn:
        cnn_model = VehicleCNN(num_classes=3, dropout_rate=0.5)
        hist, acc = train_model(
            cnn_model, "CNN_Scratch", train_loader, val_loader, class_names,
            epochs=args.epochs, lr=args.lr_cnn, weight_decay=1e-4,
            patience=7, out_dir=args.out_dir, device=device
        )
        all_histories["CNN_Scratch"] = hist

    # ── EfficientNet-B0 Transfer ──
    if not args.skip_eff:
        eff_model = TransferModel(num_classes=3, freeze_base=True, dropout_rate=0.4)
        hist, acc = train_model(
            eff_model, "EfficientNet_B0", train_loader, val_loader, class_names,
            epochs=args.epochs, lr=args.lr_eff, weight_decay=1e-5,
            patience=5, out_dir=args.out_dir, device=device
        )
        all_histories["EfficientNet_B0"] = hist

    print(f"\n✅ Training complete! Checkpoints saved to: {args.out_dir}/")
    print("   Run: streamlit run app.py")


if __name__ == "__main__":
    main()
