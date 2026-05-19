import sys
import csv
import torch
import argparse
import numpy as np
from PIL import Image
from pathlib import Path
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.transforms as T


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from configs.settings import CHECKPOINT_DIR, CLASSES, IMAGE_SIZE, OUTPUTS_GRADCAM_DIR, TEST_DIR
from src.models.cnn_se import Model


SUPPORTED_EXTENSIONS = {".jpg", 
                        ".jpeg", 
                        ".png", 
                        ".bmp", 
                        ".tif", 
                        ".tiff", 
                        ".webp"}
IMAGE_PATH = None
OUTPUT_DIR = OUTPUTS_GRADCAM_DIR
SAMPLES_PER_CLASS = 100


def resolve_default_input_dir():
    candidates = []

    if TEST_DIR:
        candidates.append(Path(TEST_DIR))

    candidates.append(PROJECT_ROOT / "data" / "Testing")

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return str(candidate)

    return None


INPUT_DIR = resolve_default_input_dir()

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.forward_handle = self.target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output
        output.register_hook(self._gradient_hook)

    def _gradient_hook(self, grad):
        self.gradients = grad

    def remove(self):
        self.forward_handle.remove()

    def generate(self, x, target_class_idx=None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)

        if target_class_idx is None:
            target_class_idx = int(logits.argmax(dim=1).item())

        score = logits[:, target_class_idx].sum()
        score.backward(retain_graph=False)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)
        cam = F.relu(cam)[0].detach().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam


def build_transform(image_size):
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def load_checkpoint(model, checkpoint_path, device):
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)


def to_overlay_image(pil_image, cam, alpha=0.4):
    image_np = np.array(pil_image)
    height, width = image_np.shape[:2]

    cam_tensor = torch.tensor(cam, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    cam_resized = F.interpolate(cam_tensor, size=(height, width), mode="bilinear", align_corners=False)
    cam_resized = cam_resized.squeeze().cpu().numpy()
    cam_resized = (cam_resized - cam_resized.min()) / (cam_resized.max() + 1e-8)

    heatmap = plt.get_cmap("jet")(cam_resized)[..., :3]
    heatmap = (heatmap * 255).astype(np.uint8)
    overlay = (image_np * (1 - alpha) + heatmap * alpha).astype(np.uint8)
    return overlay


def infer_true_class_from_path(image_path):
    parent_name = image_path.parent.name.lower()
    return parent_name if parent_name in CLASSES else "unknown"


def resolve_images(image_path, input_dir, samples_per_class):
    if image_path:
        p = Path(image_path)
        if not p.exists() or p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise FileNotFoundError(f"Invalid image path: {p}")
        return [(p, infer_true_class_from_path(p))]

    if not input_dir:
        raise ValueError("Provide --image or --input-dir")

    root = Path(input_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Invalid input directory: {root}")

    selected_items = []

    class_dirs_exist = all((root / cls_name).is_dir() for cls_name in CLASSES)
    if class_dirs_exist:
        for cls_name in CLASSES:
            class_dir = root / cls_name
            class_images = sorted([p for p in class_dir.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS])

            if not class_images:
                print(f"[WARN] No images found for class '{cls_name}' in {class_dir}")
                continue

            take_n = min(samples_per_class, len(class_images)) if samples_per_class and samples_per_class > 0 else len(class_images)
            picked = class_images[:take_n]
            selected_items.extend([(p, cls_name) for p in picked])
            print(f"[INFO] Class '{cls_name}': selected {len(picked)} / {len(class_images)} images")
    else:
        all_images = sorted([p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS])
        selected_items = [(p, infer_true_class_from_path(p)) for p in all_images]

    if not selected_items:
        raise FileNotFoundError(f"No images found in directory: {root}")

    return selected_items


def get_target_layer(model, layer_name):
    if not hasattr(model, layer_name):
        valid = ["conv1", "conv2", "conv3", "conv4"]
        raise ValueError(f"Unknown layer '{layer_name}'. Use one of: {valid}")
    return getattr(model, layer_name)


def save_visualization(pil_image, overlay, save_path, pred_name, confidence, layer_name):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(pil_image)
    axes[0].axis("off")
    axes[0].set_title(f"Original ({pred_name}, {confidence * 100:.1f}%)")

    axes[1].imshow(overlay)
    axes[1].axis("off")
    axes[1].set_title(f"Grad-CAM ({layer_name})")

    plt.tight_layout()
    fig.savefig(save_path, dpi=250)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Run Grad-CAM analysis for trained tumor model.")
    parser.add_argument("--image", type=str, default=IMAGE_PATH, help="Path to one image.")
    parser.add_argument("--input-dir", type=str, default=INPUT_DIR, help="Directory with images (recursive).")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(Path(CHECKPOINT_DIR) / "best_model.pth"),
        help="Path to model checkpoint.",
    )
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR), help="Directory to save Grad-CAM outputs.")
    parser.add_argument("--layer", type=str, default="conv4", help="Target layer name (conv1/conv2/conv3/conv4).")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE, help="Model input image size.")
    parser.add_argument("--alpha", type=float, default=0.4, help="Heatmap overlay strength from 0 to 1.")
    parser.add_argument("--csv-name", type=str, default="predictions.csv", help="CSV filename inside output directory.")
    parser.add_argument("--samples-per-class", type=int, default=SAMPLES_PER_CLASS, help="How many images to process per class folder.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = Model(num_classes=len(CLASSES)).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    layer = get_target_layer(model, args.layer)
    gradcam = GradCAM(model, layer)
    transform = build_transform(args.image_size)

    image_items = resolve_images(args.image, args.input_dir, args.samples_per_class)
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Images to process: {len(image_items)}")
    print(f"[INFO] Target layer: {args.layer}")

    rows = []

    for image_path, true_class in image_items:
        pil_image = Image.open(image_path).convert("RGB")
        x = transform(pil_image).unsqueeze(0).to(device)

        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax().item())
        pred_name = CLASSES[pred_idx]
        confidence = float(probs[pred_idx].item())

        cam = gradcam.generate(x, target_class_idx=pred_idx)
        overlay = to_overlay_image(pil_image, cam, alpha=args.alpha)

        save_name = f"{image_path.parent.name}_{image_path.stem}_gradcam_{args.layer}.png"
        save_path = output_dir / save_name
        save_visualization(pil_image, overlay, save_path, pred_name, confidence, args.layer)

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
            "output_path": str(save_path),
        }
        for class_idx, class_name in enumerate(CLASSES):
            row[f"prob_{class_name}"] = f"{float(probs[class_idx].item()) * 100:.2f}%"
        rows.append(row)

        print(f"[SAVED] {save_path} | Pred: {pred_name} ({confidence * 100:.2f}%)")

    csv_path = output_dir / args.csv_name
    if rows:
        fieldnames = ["image_name", "true_class", "predicted_class", "correct", "confidence", "image_path", "output_path"]
        fieldnames.extend([f"prob_{class_name}" for class_name in CLASSES])
        with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"[INFO] CSV saved: {csv_path}")

    gradcam.remove()


if __name__ == "__main__":
    main()