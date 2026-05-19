import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from configs.settings import OUTPUTS_GRADCAM_DIR


def parse_percent(value):
    if value is None:
        return np.nan
    text = str(value).strip().replace("%", "")
    if not text:
        return np.nan
    return float(text)


def read_predictions(csv_path):
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")
    return rows


def get_classes(rows):
    class_cols = [k for k in rows[0].keys() if k.startswith("prob_")]
    classes = [c.replace("prob_", "") for c in class_cols]
    return classes, class_cols


def plot_prediction_counts(rows, output_dir):
    pred_names = [r.get("predicted_class", "unknown") for r in rows]
    unique = sorted(set(pred_names))
    counts = [pred_names.count(c) for c in unique]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(unique, counts)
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
    colors = ["#2ca02c", "#d62728"]

    _, _, autotexts = ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 10},
    )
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
        true_cls = r.get("true_class", "unknown")
        correct = r.get("correct", "unknown")
        if true_cls == "unknown" or correct == "unknown":
            continue
        class_rows.setdefault(true_cls, []).append(correct)

    if not class_rows:
        return None

    classes = sorted(class_rows.keys())
    accs = []
    for cls in classes:
        vals = class_rows[cls]
        acc = 100.0 * sum(1 for v in vals if v == "yes") / len(vals)
        accs.append(acc)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(classes, accs)
    ax.set_title("Accuracy by True Class")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("True Class")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{acc:.1f}%", ha="center", va="bottom")

    fig.tight_layout()
    save_path = output_dir / "plot_accuracy_by_true_class.png"
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return save_path


def plot_confidence_distribution(rows, output_dir):
    conf = [parse_percent(r.get("confidence")) for r in rows]
    conf = [x for x in conf if not np.isnan(x)]
    if not conf:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(conf, bins=12, edgecolor="black")
    ax.set_title("Confidence Distribution")
    ax.set_xlabel("Confidence (%)")
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    save_path = output_dir / "plot_confidence_distribution.png"
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return save_path


def plot_average_probability_by_true_class(rows, classes, output_dir):
    grouped = {cls: [] for cls in classes}
    for r in rows:
        true_cls = r.get("true_class", "unknown")
        if true_cls not in grouped:
            continue
        probs = []
        for cls in classes:
            probs.append(parse_percent(r.get(f"prob_{cls}")))
        grouped[true_cls].append(probs)

    valid_classes = [cls for cls, vals in grouped.items() if vals]
    if not valid_classes:
        return None

    means = np.array([np.nanmean(np.array(grouped[cls]), axis=0) for cls in valid_classes])

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(means, aspect="auto")
    ax.set_title("Average Predicted Probability by True Class (%)")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_xticks(np.arange(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticks(np.arange(len(valid_classes)))
    ax.set_yticklabels(valid_classes)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Probability (%)")

    for i in range(means.shape[0]):
        for j in range(means.shape[1]):
            val = means[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", color="white" if val < 55 else "black")

    fig.tight_layout()
    save_path = output_dir / "plot_avg_probability_heatmap.png"
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    return save_path


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize Grad-CAM prediction CSV with user-friendly plots.")
    parser.add_argument(
        "--csv",
        type=str,
        default=str(OUTPUTS_GRADCAM_DIR / "predictions.csv"),
        help="Path to predictions CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUTS_GRADCAM_DIR / "csv_plots"),
        help="Directory to save plot images.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_predictions(csv_path)
    classes, _ = get_classes(rows)

    saved = []
    saved.append(plot_prediction_counts(rows, output_dir))

    maybe = plot_overall_accuracy(rows, output_dir)
    if maybe:
        saved.append(maybe)

    maybe = plot_accuracy_by_true_class(rows, output_dir)
    if maybe:
        saved.append(maybe)

    maybe = plot_confidence_distribution(rows, output_dir)
    if maybe:
        saved.append(maybe)

    maybe = plot_average_probability_by_true_class(rows, classes, output_dir)
    if maybe:
        saved.append(maybe)

    print(f"[INFO] Loaded rows: {len(rows)}")
    for path in saved:
        print(f"[SAVED] {path}")


if __name__ == "__main__":
    main()
