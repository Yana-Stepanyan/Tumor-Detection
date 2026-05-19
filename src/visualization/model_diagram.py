import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torchinfo

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from configs.settings import OUTPUTS_MODEL_VIZ_DIR
from src.models.cnn_se import Model


def block_text(title, detail):
    return f"{title}\n{detail}"


def add_box(ax, x, y, w, h, text, facecolor, edgecolor="#2F3E46", fontsize=9):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.5,
        facecolor=facecolor,
        edgecolor=edgecolor,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)
    return patch


def add_arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#34495E"},
    )


def draw_architecture_diagram(save_path):
    fig, ax = plt.subplots(figsize=(18, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.patch.set_facecolor("white")

    w = 0.12
    h = 0.16
    y = 0.64
    gap = 0.035
    x0 = 0.03

    stages = [
        block_text("Input", "3 x 224 x 224"),
        block_text("Stage 1", "Conv3x3: 3->16\nBN + ELU + SE\nMaxPool2x2\nOutput: 16 x 112 x 112"),
        block_text("Stage 2", "Conv3x3: 16->32\nBN + ELU + SE\nMaxPool2x2\nOutput: 32 x 56 x 56"),
        block_text("Stage 3", "Conv3x3: 32->64\nBN + ELU + SE\nMaxPool2x2\nOutput: 64 x 28 x 28"),
        block_text("Stage 4", "Conv3x3: 64->128\nBN + ELU + SE\nMaxPool2x2\nOutput: 128 x 14 x 14"),
    ]

    colors = ["#EAF2F8", "#D6EAF8", "#D4EFDF", "#FCF3CF", "#FADBD8"]

    centers = []
    for i, txt in enumerate(stages):
        x = x0 + i * (w + gap)
        add_box(ax, x, y, w, h, txt, colors[i], fontsize=9)
        centers.append((x + w / 2, y + h / 2, x, x + w))
        if i > 0:
            prev_x_right = centers[i - 1][3]
            add_arrow(ax, prev_x_right, y + h / 2, x, y + h / 2)

    branch_x = x0 + 5 * (w + gap)
    branch_w = 0.13
    branch_h = 0.13

    add_box(
        ax,
        branch_x,
        0.74,
        branch_w,
        branch_h,
        block_text("Avg Pool Branch", "AdaptiveAvgPool\n128 x 1 x 1"),
        "#E8DAEF",
    )
    add_box(
        ax,
        branch_x,
        0.50,
        branch_w,
        branch_h,
        block_text("Max Pool Branch", "AdaptiveMaxPool\n128 x 1 x 1"),
        "#FDEBD0",
    )

    stage4_right = centers[-1][3]
    add_arrow(ax, stage4_right, y + h / 2, branch_x, 0.80)
    add_arrow(ax, stage4_right, y + h / 2, branch_x, 0.56)

    merge_x = branch_x + branch_w + 0.03
    add_box(
        ax,
        merge_x,
        0.62,
        0.12,
        0.15,
        block_text("Concatenate", "[avg, max]\n256 features"),
        "#D5F5E3",
    )

    add_arrow(ax, branch_x + branch_w, 0.80, merge_x, 0.70)
    add_arrow(ax, branch_x + branch_w, 0.56, merge_x, 0.70)

    head_x1 = merge_x + 0.15
    add_box(ax, head_x1, 0.62, 0.10, 0.15, block_text("FC1 + ELU", "256 -> 64"), "#FCF3CF")
    add_arrow(ax, merge_x + 0.12, 0.70, head_x1, 0.70)

    head_x2 = head_x1 + 0.13
    add_box(ax, head_x2, 0.62, 0.10, 0.15, block_text("Dropout", "p=0.3"), "#FADBD8")
    add_arrow(ax, head_x1 + 0.10, 0.70, head_x2, 0.70)

    head_x3 = head_x2 + 0.13
    add_box(ax, head_x3, 0.62, 0.10, 0.15, block_text("FC2", "64 -> 4"), "#D6DBDF")
    add_arrow(ax, head_x2 + 0.10, 0.70, head_x3, 0.70)

    out_x = head_x3 + 0.13
    add_box(ax, out_x, 0.62, 0.11, 0.15, block_text("Output", "4 classes\nsoftmax at inference"), "#D6EAF8")
    add_arrow(ax, head_x3 + 0.10, 0.70, out_x, 0.70)

    add_box(
        ax,
        0.03,
        0.17,
        0.44,
        0.27,
        "SEBlock used in each stage:\nAdaptiveAvgPool -> FC(C/r) -> ReLU -> FC(C) -> Sigmoid\nChannel-wise feature recalibration",
        "#F8F9F9",
        fontsize=10,
    )

    ax.text(
        0.5,
        0.95,
        "Brain Tumor CNN with Squeeze-and-Excitation Attention",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
    )

    fig.savefig(save_path, dpi=320, bbox_inches="tight")
    plt.close(fig)


def save_summary_files(model, input_size, output_dir):
    stats = torchinfo.summary(model, input_size=input_size, verbose=0, col_names=["input_size", "output_size", "num_params"])

    summary_txt = output_dir / "model_summary.txt"
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write(str(stats))

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    layers = {
        "conv1": model.conv1.weight.numel() + model.conv1.bias.numel(),
        "conv2": model.conv2.weight.numel() + model.conv2.bias.numel(),
        "conv3": model.conv3.weight.numel() + model.conv3.bias.numel(),
        "conv4": model.conv4.weight.numel() + model.conv4.bias.numel(),
        "fc1": model.fc1.weight.numel() + model.fc1.bias.numel(),
        "fc2": model.fc2.weight.numel() + model.fc2.bias.numel(),
    }

    fig, ax = plt.subplots(figsize=(9, 6))
    names = list(layers.keys())
    values = list(layers.values())
    y_pos = np.arange(len(names))

    bars = ax.barh(y_pos, values, color="#5DADE2")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel("Parameters")
    ax.set_title("Parameter Count by Main Layer")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {val:,}", va="center", fontsize=9)

    fig.tight_layout()
    param_plot = output_dir / "model_parameters_by_layer.png"
    fig.savefig(param_plot, dpi=260)
    plt.close(fig)

    metrics_txt = output_dir / "model_metrics.txt"
    with open(metrics_txt, "w", encoding="utf-8") as f:
        f.write(f"Total params: {total_params:,}\n")
        f.write(f"Trainable params: {trainable_params:,}\n")
        f.write(f"Non-trainable params: {total_params - trainable_params:,}\n")

    return summary_txt, metrics_txt, param_plot


def parse_args():
    parser = argparse.ArgumentParser(description="Create professional diagrams and summary files for the tumor model.")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUTS_MODEL_VIZ_DIR), help="Directory for generated diagrams and summaries.")
    parser.add_argument("--image-size", type=int, default=224, help="Input image size used for summary.")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = Model(num_classes=4)

    arch_path = output_dir / "model_architecture_diagram.png"
    draw_architecture_diagram(arch_path)

    summary_txt, metrics_txt, param_plot = save_summary_files(
        model,
        input_size=(1, 3, args.image_size, args.image_size),
        output_dir=output_dir,
    )

    print(f"[SAVED] {arch_path}")
    print(f"[SAVED] {summary_txt}")
    print(f"[SAVED] {metrics_txt}")
    print(f"[SAVED] {param_plot}")


if __name__ == "__main__":
    main()
