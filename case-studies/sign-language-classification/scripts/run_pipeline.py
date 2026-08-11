"""End-to-end pipeline: download -> validate -> train -> evaluate -> report.

Usage:
    python scripts/run_pipeline.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sign_language import config, data, evaluate, preprocess, train, validate  # noqa: E402


def main() -> None:
    print("[1/6] Downloading dataset (skipped if already cached)...")
    data.download_dataset()

    print("[2/6] Loading raw train/test CSVs...")
    train_df = data.load_raw_csv(config.TRAIN_CSV)
    test_df = data.load_raw_csv(config.TEST_CSV)

    print("[3/6] Validating and cleaning training data...")
    train_df, quality_report = validate.validate_and_clean(train_df)
    test_df, test_quality_report = validate.validate_and_clean(test_df)
    print(f"  Train data quality report: {quality_report.as_dict()}")
    print(f"  Test data quality report:  {test_quality_report.as_dict()}")

    print("[4/6] Preparing features and labels...")
    X_train, y_train = preprocess.split_features_labels(train_df)
    X_test, y_test = preprocess.split_features_labels(test_df)
    X_train = preprocess.normalize_pixels(X_train)
    X_test = preprocess.normalize_pixels(X_test)

    print("[5/6] Training baseline model (PCA + Logistic Regression)...")
    pipeline = train.train_baseline(X_train, y_train)

    print("[6/6] Evaluating on the held-out test set...")
    metrics = evaluate.evaluate(pipeline, X_test, y_test)
    metrics["data_quality"] = {
        "train": quality_report.as_dict(),
        "test": test_quality_report.as_dict(),
    }
    print(f"  Test accuracy: {metrics['accuracy']:.4f}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    import numpy as np

    labels_present = sorted(set(y_train) | set(y_test))
    label_names = [config.LABEL_TO_LETTER.get(i, str(i)) for i in labels_present]
    evaluate.save_confusion_matrix_plot(
        np.array(metrics["confusion_matrix"]),
        label_names,
        config.RESULTS_DIR / "confusion_matrix.png",
    )

    print(f"Results written to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
