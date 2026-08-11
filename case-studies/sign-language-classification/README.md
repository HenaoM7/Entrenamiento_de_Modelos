# Sign Language Recognition — Static ASL Alphabet Classification

**Henao Intelligence — Data Science Case Study**

Baseline image classification for the American Sign Language (ASL) alphabet, built to demonstrate a reproducible, end-to-end, CPU-only Data Science workflow: real data-quality auditing, a documented baseline model, and honest, observed evaluation results — no simulated metrics.

---

## Executive Summary

Sign-language interpretation software (accessibility tools, educational apps, live-captioning assistants) starts with the same core capability: reliably recognizing a hand gesture from an image. This case study builds and evaluates a first classification baseline for that capability on the public Sign Language MNIST dataset, and is transparent about what a production-grade version would still need.

- **Problem:** classify a static hand-sign image into one of 24 ASL letters.
- **What we did:** audited the raw data, fixed two real data-quality defects we found, trained a baseline classifier, and evaluated it on a held-out test set.
- **Result (Observed):** **69.0% test accuracy** across 24 classes (random-guess baseline ≈ 4.2%).
- **Status:** Level 3 baseline — solid foundation, not yet production-accurate. See [Limitations](#limitations) and [Production Evolution](#production-evolution).

---

## Business Context

**Who has this problem:** organizations building accessibility tooling, ASL-learning apps, or assistive live-captioning products need a gesture-recognition component. Before investing in a full computer-vision pipeline (data collection, video handling, a production model, deployment), it's standard practice to validate feasibility on an established benchmark and establish a baseline number to beat.

**Why it matters:** a classifier that confuses visually similar letters (e.g. M/N, or single- vs. double-stroke signs) is unusable in an assistive product — errors translate directly into miscommunication. Establishing where a baseline model does and doesn't work is what tells you whether the next investment (more data, a CNN, temporal video modeling) is justified.

## Objectives

- **Business objective:** determine whether a classical ML baseline is sufficient to recognize static ASL letters, or whether the problem requires deep learning investment.
- **Analytical objective:** quantify per-letter performance (not just overall accuracy) to find which letters are confusable and why.
- **Technical objective:** build a reproducible, testable, CPU-only pipeline — no GPU or cloud dependency required to reproduce the result.

---

## Data Landscape

**Source:** [Sign Language MNIST](https://storage.googleapis.com/platzi-tf2/databasesLoadData.zip) (public dataset, Platzi mirror of the original Kaggle Sign Language MNIST set). 28×28 grayscale images, flattened to 784 pixel columns + 1 label column, split into a 27,455-row train file and a 7,172-row test file.

**Classes:** 24 static ASL letters (A–Y, excluding J and Z — both require motion and can't be represented as a single still image).

### Data Audit (real findings, not assumed)

Auditing the raw files before writing any pipeline code turned up two concrete issues:

| Finding | Detail | Handling |
|---|---|---|
| Inconsistent delimiters | The dataset ships a `sign_mnist_train_no_clean.csv` variant using `;` instead of `,` — a realistic "different upstream batch" ingestion issue | `data.py` sniffs the header line and picks the delimiter automatically |
| Corrupted rows | 2 of 27,455 training rows contain non-numeric garbage in the label/pixel fields (e.g. a literal string where a pixel intensity should be) | `validate.py` flags and drops rows that fail a numeric-format check, and reports exactly how many were dropped |
| Mislabeled "clean" file | The dataset also ships a `sign_mnist_train_clean.csv` file — but it still contains 4 duplicate rows and 3 corrupted rows. It is **not** actually clean. | We ingest the raw `_no_clean` file and clean it ourselves with an auditable, testable procedure, rather than trusting an upstream label |

No missing values or duplicate rows were found beyond the above. Full quality counts for the run that produced this README's results are in [`results/metrics.json`](results/metrics.json) under `data_quality`.

**Limitation:** all images are pre-cropped, centered, and evenly lit studio photos. Real-world deployment (a phone camera, variable background/lighting) is a materially harder distribution — see [Limitations](#limitations).

---

## Architecture

```text
Public dataset (GCS zip)
        |
        v
  data.py            -- download + delimiter-safe CSV ingestion
        |
        v
  validate.py         -- drop corrupted/duplicate rows, report counts
        |
        v
  preprocess.py        -- pixel/label split, 0-1 normalization
        |
        v
  train.py              -- PCA (50 components) + multinomial Logistic Regression
        |
        v
  evaluate.py             -- accuracy, per-class report, confusion matrix
        |
        v
  results/metrics.json, results/confusion_matrix.png
```

All boxes above are **IMPLEMENTED** and were executed to produce this README's numbers. There is no proposed/future infrastructure in this diagram — see [Production Evolution](#production-evolution) for what a deployed version would add.

## Methodology

1. **Ingest** the raw `_no_clean` CSV variant (semicolon-delimited, contains real corruption) rather than the upstream "clean" file, so the cleaning step is auditable and reproducible instead of opaque.
2. **Validate & clean**: drop rows with non-numeric label/pixel values, drop exact duplicates, cast to int. Every dropped row is counted, not silently discarded.
3. **Preprocess**: split into pixel matrix `X` (784 columns) and label vector `y`; scale pixel intensities from `[0, 255]` to `[0, 1]`.
4. **Train a baseline**: PCA to 50 components (retains ~89% of pixel variance) feeding a multinomial Logistic Regression classifier. This is a deliberately classical, CPU-only, seconds-to-train baseline — not a CNN — chosen so the result is reproducible without a GPU. See [Limitations](#limitations) for why a CNN is the natural next step, not a requirement met here.
5. **Evaluate** on the dataset's official held-out test split (a different collection batch, not a random subsample of train) — accuracy, per-letter precision/recall/F1, and a confusion matrix.

## Key Findings (Observed Results)

- **Overall test accuracy: 69.0%** (7,172 test images, 24 classes, random-guess baseline ≈ 4.2%).
- Per-letter performance is uneven — see [`results/confusion_matrix.png`](results/confusion_matrix.png) and the full per-class breakdown in [`results/metrics.json`](results/metrics.json). Some letters (e.g. class `1`) are recognized with >99% precision; others (e.g. class `5`) are recognized with much lower precision, consistent with visually similar hand shapes being confused by a linear-on-pixels model.
- The gap between "high 90s" and "50s" precision across letters is the clearest signal that a spatially-aware model (CNN) would materially help: a linear classifier on raw/PCA'd pixels has no notion of local shape, which is exactly what distinguishes similar ASL handshapes.

All numbers above are **Observed Results** from an actual run of `scripts/run_pipeline.py` against the real dataset — reproduce them by running the script yourself (see [Usage](#usage)).

## Limitations

- **Not a video/motion model.** J and Z are excluded because they require motion; a production ASL recognizer needs a video/sequence model, not a single-frame classifier.
- **Studio-quality images only.** No evaluation was done on phone-camera-quality images, varied lighting, or varied hand sizes/skin tones — real-world accuracy is very likely lower than 69%.
- **Classical baseline only.** No CNN or deep learning model was trained — 69% represents a floor to beat, not an accuracy ceiling. See below.
- **Single train/test split.** No k-fold cross-validation was run; the reported accuracy is from the dataset's one official test split.

## Production Evolution

*(Proposed — not implemented here)*

- Replace the PCA + Logistic Regression baseline with a small CNN (e.g. 2-3 conv blocks), which is the standard architecture for this exact problem and would be expected to substantially outperform a linear baseline.
- Evaluate on real-world (non-studio) images to measure the actual distribution shift before considering deployment.
- Extend to a video/sequence model to support the two excluded motion letters (J, Z) and continuous sign recognition rather than isolated letters.
- Wrap the trained model behind a lightweight inference API for integration into an accessibility product.

---

## Technology Stack

pandas, NumPy, scikit-learn (PCA, Logistic Regression, metrics), Matplotlib, pytest. CPU-only — no GPU or cloud service required.

## Project Structure

```text
sign-language-classification/
├── src/sign_language/
│   ├── config.py       # paths & constants
│   ├── data.py          # download + delimiter-safe ingestion
│   ├── validate.py       # data quality checks & cleaning
│   ├── preprocess.py      # feature/label prep
│   ├── train.py            # baseline model
│   └── evaluate.py          # metrics & confusion matrix plot
├── scripts/run_pipeline.py   # end-to-end orchestration
├── tests/                      # unit tests (synthetic fixtures, no network)
└── results/                     # metrics.json, confusion_matrix.png (committed)
```

## Installation

```bash
cd case-studies/sign-language-classification
pip install -r requirements.txt
```

## Usage

```bash
python scripts/run_pipeline.py
```

Downloads the dataset on first run (~70 MB, cached under `data/`, gitignored), then reproduces every result in this README from scratch in well under a minute on a laptop CPU.

## Testing

```bash
pytest tests/ -v
```

7 tests covering delimiter-detection ingestion, data-quality cleaning (corrupted/duplicate rows), feature preprocessing, and a train/evaluate smoke test — all on small synthetic fixtures, no network access or real dataset required.

## Reproducibility

Fixed random seed (`RANDOM_STATE = 42`) for PCA and Logistic Regression. The dataset URL is a stable public GCS object; re-running `scripts/run_pipeline.py` reproduces this README's numbers exactly.

## Henao Intelligence

This case study demonstrates Henao Intelligence's approach to applied Data Science: audit the data before trusting it, establish an honest baseline before reaching for a bigger model, and report only what was actually measured.
