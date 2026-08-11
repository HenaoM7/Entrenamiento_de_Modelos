import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sign_language import evaluate, train  # noqa: E402


def test_train_baseline_and_evaluate_smoke():
    """Fit/predict round-trip on tiny synthetic data (not the real dataset)."""
    rng = np.random.default_rng(0)
    n_samples, n_features = 60, 784
    X_train = rng.random((n_samples, n_features), dtype=np.float32)
    y_train = rng.integers(0, 3, size=n_samples)
    X_test = rng.random((10, n_features), dtype=np.float32)
    y_test = rng.integers(0, 3, size=10)

    pipeline = train.train_baseline(X_train, y_train)
    metrics = evaluate.evaluate(pipeline, X_test, y_test)

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["n_test_samples"] == 10
    confusion = metrics["confusion_matrix"]
    assert 1 <= len(confusion) <= 3
    assert all(len(row) == len(confusion) for row in confusion)
