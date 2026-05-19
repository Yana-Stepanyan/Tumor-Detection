import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "Training"
TEST_DIR = DATA_DIR / "Testing"

TRAIN_GLIOMA_DIR = TRAIN_DIR / "glioma"
TRAIN_MENINGIOMA_DIR = TRAIN_DIR / "meningioma"
TRAIN_NOTUMOR_DIR = TRAIN_DIR / "notumor"
TRAIN_PITUITARY_DIR = TRAIN_DIR / "pituitary"

TEST_GLIOMA_DIR = TEST_DIR / "glioma"
TEST_MENINGIOMA_DIR = TEST_DIR / "meningioma"
TEST_NOTUMOR_DIR = TEST_DIR / "notumor"
TEST_PITUITARY_DIR = TEST_DIR / "pituitary"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINT_DIR = Path(os.getenv("CHECKPOINT_DIR", str(MODELS_DIR / "checkpoints")))
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_TRAINING_DIR = OUTPUTS_DIR / "training"
OUTPUTS_GRADCAM_DIR = OUTPUTS_DIR / "gradcam"
OUTPUTS_ALL_DATA_DIR = OUTPUTS_DIR / "all_data"
OUTPUTS_MODEL_VIZ_DIR = OUTPUTS_DIR / "model_viz"
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50
LR = 3e-4
SEED = 42
NUM_WORKERS = 0