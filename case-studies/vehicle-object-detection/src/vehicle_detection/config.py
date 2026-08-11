"""Configuration for the vehicle/motorcycle object-detection pipeline.

All filesystem locations are read from environment variables instead of
being hardcoded to a Google Colab session (``/content/drive/...``), so the
pipeline can run in any environment once the required inputs are supplied.
"""

import os
from pathlib import Path

# Class label -> integer id used throughout the TensorFlow Object Detection
# API (pbtxt label map, TFRecord label column, model num_classes).
CLASSES: dict[str, int] = {"carro": 1, "motos": 2}

DATA_DIR = Path(os.environ.get("VEHICLE_DETECTION_DATA_DIR", "data"))
ANNOTATIONS_JSON = Path(
    os.environ.get("VEHICLE_DETECTION_ANNOTATIONS_JSON", DATA_DIR / "annotations.json")
)
IMAGE_DIR = Path(os.environ.get("VEHICLE_DETECTION_IMAGE_DIR", DATA_DIR / "images"))
LABEL_MAP_PATH = Path(os.environ.get("VEHICLE_DETECTION_LABEL_MAP", DATA_DIR / "label_map.pbtxt"))

TRAIN_RECORD_PATH = Path(os.environ.get("VEHICLE_DETECTION_TRAIN_RECORD", DATA_DIR / "train.record"))
TEST_RECORD_PATH = Path(os.environ.get("VEHICLE_DETECTION_TEST_RECORD", DATA_DIR / "test.record"))

# SSD MobileNet V2 FPN-Lite 320x320 fine-tuning defaults.
BATCH_SIZE = 4
PRETRAINED_CHECKPOINT_DIR = Path(
    os.environ.get("VEHICLE_DETECTION_PRETRAINED_CHECKPOINT", "pretrained/checkpoint/ckpt-0")
)
