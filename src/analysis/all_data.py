import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from configs.settings import CHECKPOINT_DIR, CLASSES, IMAGE_SIZE, OUTPUTS_ALL_DATA_DIR, TEST_DIR
from src.models.cnn_se import Model


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_MODE = "limit"  # "all" or "limit"
DEFAULT_MAX_IMAGES = 400
SEED = 42


def resolve_default_input_dir():
    candidates = []

    if TEST_DIR:
        candidates.append(Path(TEST_DIR))

    candidates.append(PROJECT_ROOT / "data" / "Testing")

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate

    return None


def parse_percent(value):
    if value is None:
        return np.nan
    text = str(value).strip().replace("%", "")
    if not text:
        return np.nan
    return float(text)


def load_checkpoint(model, checkpoint_path, device):
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)


def build_transform(image_size):
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def collect_all_images(input_dir):
    class_dirs_exist = all((input_dir / class_name).is_dir() for class_name in CLASSES)
    items = []

    if class_dirs_exist:
        for class_name in CLASSES:
            class_dir = input_dir / class_name
            class_images = sorted([p for p in class_dir.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS])
            items.extend((p, class_name) for p in class_images)
    else:
        all_images = sorted([p for p in input_dir.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS])
        for p in all_images:
            parent_name = p.parent.name.lower()
            true_class = parent_name if parent_name in CLASSES else "unknown"
            items.append((p, true_class))

    return items


def select_images(items, mode, max_images, seed):
    if mode == "all":
        return items

    if max_images <= 0:
        return []

    grouped = {class_name: [] for class_name in CLASSES}
    unknown = []
    for item in items:
        _, true_class = item
        if true_class in grouped:
            grouped[true_class].append(item)
        else:
            unknown.append(item)

    rng = np.random.default_rng(seed)
    selected = []

    known_total = sum(len(v) for v in grouped.values())
    if known_total > 0:
        per_class = max_images // len(CLASSES)
        remainder = max_images % len(CLASSES)

        for class_idx, class_name in enumerate(CLASSES):
            class_items = grouped[class_name]
            if not class_items:
                continue
            target_n = per_class + (1 if class_idx < remainder else 0)
            target_n = min(target_n, len(class_items))
            if target_n > 0:
                idx = rng.choice(len(class_items), size=target_n, replace=False)
                selected.extend(class_items[i] for i in idx)

        if len(selected) < max_images:
            remaining_pool = []
            selected_set = set(path for path, _ in selected)
            for class_name in CLASSES:
                for path, tcls in grouped[class_name]:
                    if path not in selected_set:
                        remaining_pool.append((path, tcls))
            fill_n = min(max_images - len(selected), len(remaining_pool))
            if fill_n > 0:
                idx = rng.choice(len(remaining_pool), size=fill_n, replace=False)
                selected.extend(remaining_pool[i] for i in idx)
    else:
        fill_n = min(max_images, len(unknown))
        if fill_n > 0:
            idx = rng.choice(len(unknown), size=fill_n, replace=False)
            selected.extend(unknown[i] for i in idx)

    selected.sort(key=lambda x: str(x[0]))
    return selected


def save_csv(rows, csv_path):
    fieldnames = [
        "image_name",
        "true_class",
        "predicted_class",
        "correct",
        "confidence",
        "image_path",
    ]
    fieldnames.extend([f"prob_{class_name}" for class_name in CLASSES])

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_prediction_counts(rows, output_dir):
    pred_names = [r.get("predicted_class", "unknown") for r in rows]
    unique = sorted(set(pred_names))
    counts = [pred_names.count(c) for c in unique]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(unique, counts, color="#5DADE2")
    ax.set_title("Predicted Class Counts")
    ax.set_ylabel("Number of Images")
    ax.set_xlabel("Predicted Class")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(cnt), ha="center", va="bottom")

    fig.tight_layout()
    save_path = output_dir / "plot_predicted_class_counts.png"
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return save_path


def plot_overall_accuracy(rows, output_dir):
    scored = [r for r in rows if r.get("correct") in {"yes", "no"}]
    if not scored:
        return None

    yes_count = sum(1 for r in scored if r.get("correct") == "yes")
    no_count = sum(1 for r in scored if r.get("correct") == "no")

    fig, ax = plt.subplots(figsize=(6, 5))
    values = [yes_count, no_count]
    labels = ["Correct", "Incorrect"]
    colors = ["#27AE60", "#E74C3C"]

    _, _, autotexts = ax.pie(values, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
    for t in autotexts:
        t.set_color("white")

    ax.set_title(f"Overall Accuracy ({yes_count}/{len(scored)})")
    fig.tight_layout()

    save_path = output_dir / "plot_overall_accuracy_pie.png"
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return save_path


def plot_accuracy_by_true_class(rows, output_dir):
    class_rows = {}
    for r in rows:
        true_class = r.get("true_class", "unknown")
        correct = r.get("correct", "unknown")
        if true_class == "unknown" or correct == "unknown":
            continue
        class_rows.setdefault(true_class, []).append(correct)

    if not class_rows:
        return None

    classes = sorted(class_rows.keys())
    accs = []
    for class_name in classes:
        vals = class_rows[class_name]
        acc = 100.0 * sum(1 for v in vals if v == "yes") / len(vals)
        accs.append(acc)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(classes, accs, color="#48C9B0")
    ax.set_title("Accuracy by True Class", pad=18)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("True Class")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.subplots_adjust(top=0.86)

    for bar, acc in zip(bars, accs):
        label_y = min(acc + 1.5, 103.5)
        ax.text(bar.get_x() + bar.get_width() / 2, label_y, f"{acc:.1f}%", ha="center", va="bottom")

    fig.tight_layout()
    save_path = output_dir / "plot_accuracy_by_true_class.png"
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return save_path


def plot_confidence_distribution(rows, output_dir):
    confidence = [parse_percent(r.get("confidence")) for r in rows]
    confidence = [x for x in confidence if not np.isnan(x)]
    if not confidence:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(confidence, bins=12, edgecolor="black", color="#AF7AC5")
    ax.set_title("Confidence Distribution")
    ax.set_xlabel("Confidence (%)")
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    save_path = output_dir / "plot_confidence_distribution.png"
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return save_path


def plot_average_probability_by_true_class(rows, output_dir):
    grouped = {class_name: [] for class_name in CLASSES}

    for r in rows:
        true_class = r.get("true_class", "unknown")
        if true_class not in grouped:
            continue
        probs = [parse_percent(r.get(f"prob_{class_name}")) for class_name in CLASSES]
        grouped[true_class].append(probs)

    valid_classes = [class_name for class_name in CLASSES if grouped[class_name]]
    if not valid_classes:
        return None

    means = np.array([np.nanmean(np.array(grouped[class_name]), axis=0) for class_name in valid_classes])

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(means, aspect="auto")
    ax.set_title("Average Predicted Probability by True Class (%)")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_xticks(np.arange(len(CLASSES)))
    ax.set_xticklabels(CLASSES)
    ax.set_yticks(np.arange(len(valid_classes)))
    ax.set_yticklabels(valid_classes)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Probability (%)")

    for i in range(means.shape[0]):
        for j in range(means.shape[1]):
            val = means[i, j]
            text_color = "white" if val < 55 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=text_color)

    fig.tight_layout()
    save_path = output_dir / "plot_avg_probability_heatmap.png"
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return save_path


def parse_args():
    parser = argparse.ArgumentParser(description="Run all-data analysis: prediction CSV + plots, without saving Grad-CAM images.")
    parser.add_argument("--input-dir", type=str, default=None, help="Dataset folder path.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(CHECKPOINT_DIR / "best_model.pth"),
        help="Path to model checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUTS_ALL_DATA_DIR),
        help="Folder for CSV and plots.",
    )
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE, help="Input image size.")
    parser.add_argument("--mode", choices=["all", "limit"], default=DEFAULT_MODE, help="Process all images or only a limited sample.")
    parser.add_argument("--max-images", type=int, default=DEFAULT_MAX_IMAGES, help="Number of images used in limit mode.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for sampling.")
    return parser.parse_args()


def main():
    args = parse_args()

    input_dir = Path(args.input_dir) if args.input_dir else resolve_default_input_dir()
    if input_dir is None or not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError("Input directory not found. Use --input-dir with a valid path.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(num_classes=len(CLASSES)).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    transform = build_transform(args.image_size)

    all_items = collect_all_images(input_dir)
    if not all_items:
        raise FileNotFoundError(f"No images found in {input_dir}")

    selected_items = select_images(all_items, args.mode, args.max_images, args.seed)
    if not selected_items:
        raise ValueError("No images selected. Check --mode and --max-images settings.")

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Input directory: {input_dir}")
    print(f"[INFO] Total found: {len(all_items)}")
    print(f"[INFO] Selected: {len(selected_items)} (mode={args.mode})")

    rows = []
    for image_path, true_class in selected_items:
        image = Image.open(image_path).convert("RGB")
        x = transform(image).unsqueeze(0).to(device)

        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax().item())
        pred_name = CLASSES[pred_idx]
        confidence = float(probs[pred_idx].item())

        is_correct = "yes" if true_class != "unknown" and pred_name == true_class else "no"
        if true_class == "unknown":
            is_correct = "unknown"

        row = {
            "image_name": image_path.name,
            "true_class": true_class,
            "predicted_class": pred_name,
            "correct": is_correct,
            "confidence": f"{confidence * 100:.2f}%",
            "image_path": str(image_path),
        }
        for class_idx, class_name in enumerate(CLASSES):
            row[f"prob_{class_name}"] = f"{float(probs[class_idx].item()) * 100:.2f}%"

        rows.append(row)

    csv_path = output_dir / "predictions.csv"
    save_csv(rows, csv_path)

    saved_plots = []
    saved_plots.append(plot_prediction_counts(rows, output_dir))

    maybe = plot_overall_accuracy(rows, output_dir)
    if maybe:
        saved_plots.append(maybe)

    maybe = plot_accuracy_by_true_class(rows, output_dir)
    if maybe:
        saved_plots.append(maybe)

    maybe = plot_confidence_distribution(rows, output_dir)
    if maybe:
        saved_plots.append(maybe)

    maybe = plot_average_probability_by_true_class(rows, output_dir)
    if maybe:
        saved_plots.append(maybe)

    print(f"[SAVED] {csv_path}")
    for plot_path in saved_plots:
        print(f"[SAVED] {plot_path}")


if __name__ == "__main__":
    main()
