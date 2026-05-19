import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from configs.settings import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    CLASSES,
    EPOCHS,
    IMAGE_SIZE,
    LR,
    NUM_WORKERS,
    OUTPUTS_TRAINING_DIR,
    SEED,
    TEST_DIR,
    TRAIN_DIR,
)
from src.models.cnn_se import Model


def stratified_train_val_split(dataset, val_size=0.15, seed=42):
    indices = np.arange(len(dataset))
    labels = np.array([label for _, label in dataset.samples])

    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_size,
        stratify=labels,
        random_state=seed
    )

    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)

    print(f"[SPLIT] Train: {len(train_dataset)} | Val: {len(val_dataset)}")
    return train_dataset, val_dataset


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="Training Epoch"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def collect_predictions(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_targets.extend(labels.numpy())

    return np.array(all_preds), np.array(all_targets)


def compute_class_weights_from_subset(full_dataset, subset: Subset, num_classes: int, device):
    """
    Compute balanced class weights from the *actual train subset* (safe order: 0..num_classes-1).
    """
    y = np.array([full_dataset.samples[i][1] for i in subset.indices])  # integer labels
    classes = np.arange(num_classes)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    weights = torch.tensor(weights, dtype=torch.float32, device=device)
    return weights


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] Device:", device)

    # ------------------------------
    # Transforms
    # ------------------------------
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE + 20, IMAGE_SIZE + 20)),
        transforms.RandomCrop((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(7),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.03, contrast=0.03),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                            [0.229, 0.224, 0.225]),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    # ------------------------------
    # Datasets
    # ------------------------------
    # NOTE: for stratified split we need labels => use ImageFolder once, then split indices,
    # and apply transforms via the same underlying dataset objects.

    full_train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=eval_transform)

    print("[INFO] Classes from dataset:", full_train_dataset.classes)
    print("[INFO] Train total:", len(full_train_dataset))
    print("[INFO] Test total:", len(test_dataset))

    if full_train_dataset.classes != CLASSES:
        print("[WARN] Folder class order != CLASSES in configs/settings.py")
        print("       dataset.classes:", full_train_dataset.classes)
        print("       CLASSES:", CLASSES)

    # Stratified split
    train_dataset, val_dataset = stratified_train_val_split(full_train_dataset, val_size=0.15, seed=SEED)
    # IMPORTANT: val_dataset should NOT have augmentation.
    # Easiest fix: create a second ImageFolder with eval_transform and reuse the same indices.
    full_train_eval = datasets.ImageFolder(TRAIN_DIR, transform=eval_transform)
    val_dataset = Subset(full_train_eval, val_dataset.indices)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # ------------------------------
    # Model / Optim / Loss
    # ------------------------------
    num_classes = len(full_train_dataset.classes)
    model = Model(num_classes=num_classes).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=LR, 
        weight_decay=1e-4)

    # Correct class weights (from actual train subset)
    class_weights = compute_class_weights_from_subset(full_train_dataset, train_dataset, num_classes, device)
    print("[INFO] Class weights (index order):", class_weights.detach().cpu().numpy())

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=7,
        threshold=0.01,          
        threshold_mode="rel",
        cooldown=2,
        min_lr=1e-6,
)

    # ------------------------------
    # Training
    # ------------------------------
    best_val_acc = 0.0
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_TRAINING_DIR.mkdir(parents=True, exist_ok=True)

    best_model_path = CHECKPOINT_DIR / "best_model.pth"

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []


    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(metrics=val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"Epoch [{epoch}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% "
            f"| Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% "
            f"| LR: {current_lr:.6f}"
        )

        # save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"[SAVE] New best model (val_acc={best_val_acc*100:.2f}%) -> {best_model_path}")

        # save every epoch with val_acc in name
        checkpoint_path = CHECKPOINT_DIR / f"epoch_{epoch:03d}_valacc_{val_acc:.4f}.pth"
        torch.save(model.state_dict(), str(checkpoint_path))

    print("\n[INFO] Training finished.")
    print(f"[INFO] Best validation accuracy: {best_val_acc*100:.2f}%")

    # ------------------------------
    # Load best model + Test evaluation
    # ------------------------------
    if best_model_path.exists():
        model.load_state_dict(torch.load(str(best_model_path), map_location=device))
        print("[INFO] Loaded best model for TEST evaluation.")
    else:
        print("[WARN] Best model not found, using last epoch model.")

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nTEST Accuracy: {test_acc*100:.2f}% | TEST Loss: {test_loss:.4f}")

    preds, targets = collect_predictions(model, test_loader, device)

    class_names = test_dataset.classes
    report = classification_report(targets, preds, target_names=class_names, zero_division=0)
    cm = confusion_matrix(targets, preds)

    print("\n=== CLASSIFICATION REPORT (TEST) ===")
    print(report)
    print("=== CONFUSION MATRIX (TEST) ===")
    print(cm)

    # curves
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss")
    plt.plot(range(1, len(val_losses) + 1), val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)

    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(train_accs) + 1), train_accs, label="Train Acc")
    plt.plot(range(1, len(val_accs) + 1), val_accs, label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)

    plt.tight_layout()
    curves_path = OUTPUTS_TRAINING_DIR / "loss_acc_curves.png"
    plt.savefig(str(curves_path))
    plt.show()

    results_path = OUTPUTS_TRAINING_DIR / "results.txt"
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("TEST SET\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))

    print(f"\n[INFO] Saved: {best_model_path}, {results_path}, {curves_path}")


if __name__ == "__main__":
    main()