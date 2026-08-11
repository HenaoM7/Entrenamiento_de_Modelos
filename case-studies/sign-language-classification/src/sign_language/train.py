"""Baseline model training.

The baseline is deliberately classical (PCA + multinomial logistic
regression) rather than a CNN: this repository targets CPU-only,
GPU-free reproducibility. A convolutional model is documented as a
Future Improvement in the case study README, where it belongs given it
was never trained or evaluated here.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("pca", PCA(n_components=config.PCA_COMPONENTS, random_state=config.RANDOM_STATE)),
            ("classifier", LogisticRegression(max_iter=300, random_state=config.RANDOM_STATE)),
        ]
    )


def train_baseline(X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    return pipeline
