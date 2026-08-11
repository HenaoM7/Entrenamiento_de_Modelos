import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sign_language import config, preprocess  # noqa: E402


def test_split_features_labels_shapes():
    n_rows = 3
    data = {config.LABEL_COLUMN: [0, 1, 2]}
    for col in config.PIXEL_COLUMNS:
        data[col] = [5, 10, 15]
    df = pd.DataFrame(data)

    X, y = preprocess.split_features_labels(df)

    assert X.shape == (n_rows, len(config.PIXEL_COLUMNS))
    assert y.tolist() == [0, 1, 2]


def test_normalize_pixels_scales_to_unit_range():
    X = np.array([[0, 255], [127.5, 255]], dtype=np.float32)

    normalized = preprocess.normalize_pixels(X)

    assert normalized.min() >= 0.0
    assert normalized.max() <= 1.0
    assert np.isclose(normalized[0, 1], 1.0)
