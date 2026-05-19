import os
import sys
import argparse
import numpy as np
from PIL import Image
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from configs.settings import DATA_DIR


def is_image_file(name: str) -> bool:
    lower = name.lower()
    return lower.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))


def iter_image_files(root_dir: str):
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if is_image_file(filename):
                yield os.path.join(dirpath, filename)


def compute_stats(image_paths):
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sum_sq = np.zeros(3, dtype=np.float64)
    total_pixels = 0
    widths = []
    heights = []

    for path in image_paths:
        with Image.open(path) as img:
            img = img.convert("RGB")
            arr = np.asarray(img, dtype=np.float32) / 255.0

        heights.append(arr.shape[0])
        widths.append(arr.shape[1])
        pixels = arr.shape[0] * arr.shape[1]
        total_pixels += pixels
        channel_sum += arr.reshape(-1, 3).sum(axis=0)
        channel_sum_sq += (arr.reshape(-1, 3) ** 2).sum(axis=0)

    if total_pixels == 0:
        return None

    mean = channel_sum / total_pixels
    std = np.sqrt(channel_sum_sq / total_pixels - mean ** 2)

    return {
        "mean": mean,
        "std": std,
        "widths": widths,
        "heights": heights,
        "total_pixels": total_pixels,
    }


def summarize_split(split_dir: str):
    class_counts = defaultdict(int)
    class_files = defaultdict(list)

    if not os.path.isdir(split_dir):
        return None

    for class_name in sorted(os.listdir(split_dir)):
        class_path = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        for img_path in iter_image_files(class_path):
            class_counts[class_name] += 1
            class_files[class_name].append(img_path)

    return class_counts, class_files


def print_stats(title, class_counts, class_files):
    total = sum(class_counts.values())
    print(f"\n{title}")
    print("-" * len(title))
    print(f"Total images: {total}")

    for class_name in sorted(class_counts.keys()):
        print(f"  {class_name}: {class_counts[class_name]}")

    all_files = []
    for files in class_files.values():
        all_files.extend(files)

    stats = compute_stats(all_files)
    if stats is None:
        print("No images found for stats.")
        return

    mean = stats["mean"]
    std = stats["std"]
    widths = stats["widths"]
    heights = stats["heights"]

    print("\nImage stats (RGB, normalized 0-1):")
    print(f"  Mean: {mean[0]:.6f}, {mean[1]:.6f}, {mean[2]:.6f}")
    print(f"  Std:  {std[0]:.6f}, {std[1]:.6f}, {std[2]:.6f}")
    print("\nImage size stats (pixels):")
    print(f"  Width  - min: {min(widths)}, max: {max(widths)}, mean: {np.mean(widths):.2f}")
    print(f"  Height - min: {min(heights)}, max: {max(heights)}, mean: {np.mean(heights):.2f}")


def main():
    parser = argparse.ArgumentParser(description="Summarize dataset stats for Training/Testing folders.")
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="Root data directory")
    parser.add_argument("--train", default="Training", help="Training folder name")
    parser.add_argument("--test", default="Testing", help="Testing folder name")
    args = parser.parse_args()

    train_dir = os.path.join(args.data_dir, args.train)
    test_dir = os.path.join(args.data_dir, args.test)

    train_summary = summarize_split(train_dir)
    test_summary = summarize_split(test_dir)

    if train_summary is None:
        print(f"Training folder not found: {train_dir}")
    else:
        print_stats("Training Summary", *train_summary)

    if test_summary is None:
        print(f"Testing folder not found: {test_dir}")
    else:
        print_stats("Testing Summary", *test_summary)


if __name__ == "__main__":
    main()
