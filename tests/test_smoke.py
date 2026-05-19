import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.analysis.data_summary import compute_stats
from src.analysis.plot_csv import parse_percent
from src.models.cnn_se import Model


def test_parse_percent():
    assert parse_percent("98.5%") == 98.5
    assert np.isnan(parse_percent(""))
    assert np.isnan(parse_percent(None))


def test_model_forward_shape():
    model = Model(num_classes=4)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 4)


def test_compute_stats(tmp_path: Path):
    img_path = tmp_path / "test.png"
    img = Image.new("RGB", (10, 20), color=(128, 64, 32))
    img.save(img_path)

    stats = compute_stats([str(img_path)])
    assert stats is not None
    assert stats["total_pixels"] == 200
    assert len(stats["widths"]) == 1
    assert len(stats["heights"]) == 1
