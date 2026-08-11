"""Feature/label extraction and normalization."""

import numpy as np
import pandas as pd

from . import config


def split_features_labels(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    y = df[config.LABEL_COLUMN].to_numpy()
    X = df[config.PIXEL_COLUMNS].to_numpy(dtype=np.float32)
    return X, y


def normalize_pixels(X: np.ndarray) -> np.ndarray:
    """Scale raw 0-255 pixel intensities to the [0, 1] range."""
    return X / 255.0
