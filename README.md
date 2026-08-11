# Henao Intelligence — Computer Vision Case Studies

Two reproducible, tested computer-vision case studies demonstrating an end-to-end applied Data Science / Data Engineering workflow: audit the data first, build a tested pipeline, report only what was actually measured, and be explicit about what's implemented versus proposed.

## Case Studies

### 1. [Sign Language Recognition](case-studies/sign-language-classification/) — Data Science

Baseline classifier for the static ASL alphabet. Fully executed end-to-end on real public data: real data-quality findings, a trained baseline model, and **observed test accuracy of 69.0%** across 24 classes.

**Status:** Level 3 — reproducible baseline with honestly reported limitations.

### 2. [Vehicle & Motorcycle Object Detection](case-studies/vehicle-object-detection/) — Data Engineering

A tested data pipeline (annotation conversion, TFRecord generation) for fine-tuning an SSD MobileNet object detector. Model training itself is designed but not executed — no annotated vehicle dataset was available, and no accuracy numbers are claimed.

**Status:** Level 2-3 — working, tested data pipeline; training is a documented next step, not a delivered model.

---

## How These Case Studies Are Organized

Each case study is self-contained: its own `README.md` (business case, architecture, methodology, results, limitations), `src/`, `tests/`, and `requirements.txt`. Every claimed result in either README was actually produced by running the code in this repository — see each case study's own **Implementation Status** section for exactly what was executed versus what remains proposed.

```text
case-studies/
├── sign-language-classification/   # Data Science: classification, real dataset, real results
└── vehicle-object-detection/       # Data Engineering: pipeline, synthetic-fixture tests only
```

## Henao Intelligence

Henao Intelligence builds Data Analytics, Data Science, Data Engineering, and AI solutions that connect a real business problem to a working, honestly evaluated technical solution — no invented metrics, no technology added without a reason tied to the problem.
