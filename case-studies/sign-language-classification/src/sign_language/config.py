"""Paths and constants for the sign-language classification pipeline."""

from pathlib import Path

DATASET_URL = "https://storage.googleapis.com/platzi-tf2/databasesLoadData.zip"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_ZIP_PATH = DATA_DIR / "databasesLoadData.zip"
EXTRACTED_DIR = DATA_DIR / "extracted"

TRAIN_CSV = EXTRACTED_DIR / "sign_mnist_train" / "sign_mnist_train_no_clean.csv"
TEST_CSV = EXTRACTED_DIR / "sign_mnist_test" / "sign_mnist_test.csv"

RESULTS_DIR = PROJECT_ROOT / "results"

IMAGE_SIZE = 28
PIXEL_COLUMNS = [f"pixel{i}" for i in range(1, IMAGE_SIZE * IMAGE_SIZE + 1)]
LABEL_COLUMN = "label"

# Sign Language MNIST covers the static ASL alphabet, excluding J and Z
# (both require motion and cannot be represented as a single still image).
LABEL_TO_LETTER = {i: chr(ord("A") + i) for i in range(25) if i != 9}

PCA_COMPONENTS = 50
RANDOM_STATE = 42
