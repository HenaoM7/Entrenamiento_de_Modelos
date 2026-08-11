# Vehicle & Motorcycle Object Detection — Data Engineering Pipeline

**Henao Intelligence — Data Engineering / Computer Vision Case Study**

A reproducible data pipeline for fine-tuning an SSD MobileNet object detector to localize cars and motorcycles in images, built around the TensorFlow Object Detection API. This case study is presented with a deliberately strict line between what was actually executed and what is architecturally designed but not run — see [Implementation Status](#implementation-status) before anything else.

---

## Executive Summary

Traffic monitoring, parking-lot analytics, and fleet-tracking products all start with the same primitive: detecting and localizing vehicles in an image, not just classifying the image as a whole. This case study packages the data-preparation half of that problem — converting raw annotations into the TFRecord format the TensorFlow Object Detection API trains on — as a clean, tested, reusable pipeline, and documents the remaining steps (actual model training) as a well-defined next stage rather than claiming a trained model that doesn't exist.

- **Problem:** given an image and hand-labeled bounding boxes for "carro" (car) and "motos" (motorcycle), prepare it for object-detector fine-tuning.
- **What was actually built and run:** annotation conversion (JSON → CSV) and TFRecord generation, both exercised end-to-end against synthetic test fixtures with real TensorFlow serialization/deserialization.
- **What was not run:** model training itself. No labeled vehicle image dataset was available in this environment, and training requires the TensorFlow Object Detection API (a large, non-pip-installable dependency) plus GPU time. No accuracy numbers are reported because no model was trained.
- **Status:** Level 2-3 — a working, tested data pipeline; model training is designed but not executed.

---

## Implementation Status

Henao Intelligence reports capability honestly. Every component below is labeled by what actually happened:

| Component | Status | Evidence |
|---|---|---|
| Label map generation (`label_map.py`) | **IMPLEMENTED** | Unit tested, runs standalone |
| JSON annotation → CSV conversion (`annotations.py`) | **IMPLEMENTED** | Unit tested against synthetic annotation fixtures |
| CSV → TFRecord generation (`tfrecords.py`) | **IMPLEMENTED** | Integration-tested: a real synthetic image is written, converted to a real TFRecord using TensorFlow, then read back and its contents verified |
| SSD pipeline.config fine-tuning setup (`pipeline_config.py`) | **DEMONSTRATED (code only)** | Code is written and mirrors a working Colab notebook, but requires the TensorFlow Object Detection API (`tensorflow/models/research`, built with `protoc`) which is not installed in this environment. Not executed here. |
| Model training / fine-tuning run | **PROPOSED** | Requires a real labeled image dataset (none was available) and GPU time. No training was attempted, and no accuracy/mAP numbers are reported anywhere in this repo for this case study. |
| Trained model / inference | **PROPOSED** | Depends on the above |

No business-impact or accuracy claims are made for this case study — there is no trained model to measure.

---

## Business Context

**Who has this problem:** teams building traffic-monitoring dashboards, smart-parking systems, or fleet-visibility tools need to detect and count/localize vehicles by type in camera footage — a different task from whole-image classification, since multiple objects with positions matter.

**Why it matters:** the data-engineering step (turning inconsistent, hand-labeled annotation exports into a training-ready format) is where computer-vision projects most often stall — annotation schemas vary by labeling tool, and a broken TFRecord silently produces a broken model. Getting this step right, tested, and reusable is a prerequisite for any detection model, regardless of which architecture eventually trains on it.

## Objectives

- **Business objective:** establish a repeatable path from raw, tool-exported annotations to a model-ready dataset, so future model iterations aren't blocked re-deriving this each time.
- **Technical objective:** decouple the parts of the pipeline that need heavy, hard-to-install dependencies (the full Object Detection API) from the parts that don't, so as much as possible can be built, tested, and verified without that dependency.

---

## Data Landscape

**Expected input:** a JSON annotation export with one entry per image (`image`, `width`, `height`, `tags: [{name, pos: {x, y, w, h}}]`) plus the corresponding image files. This schema matches a common labeling-tool export format; no assumption is made about which tool produced it beyond that shape.

**Classes:** `carro` (car) → id 1, `motos` (motorcycle) → id 2 (`src/vehicle_detection/config.py`).

**What's missing:** no actual annotated image dataset was available in this environment — the original project referenced files on a personal Google Drive (`/content/drive/MyDrive/...`) that aren't accessible outside that Colab session. All tests therefore use small synthetic fixtures that match the real schema, not real vehicle photos.

---

## Architecture

```text
IMPLEMENTED (this repo, tested):

  Annotation JSON (per-image boxes)
          |
          v
  annotations.py        -- flatten to Pascal-VOC style CSV
          |
          v
  tfrecords.py            -- group by image, encode to TFRecord
          |
          v
  train.record / test.record


DEMONSTRATED, not executed here (requires Object Detection API):

  pipeline_config.py        -- configure SSD MobileNet pipeline.config
          |
          v
  [TF Object Detection API training loop]   <- PROPOSED, not run
          |
          v
  Fine-tuned detector
```

The split between the top and bottom halves of this diagram is the actual state of this project — not an aspiration. See [Production Evolution](#production-evolution) for how the bottom half would be completed.

## Methodology

1. **Label map**: `label_map.py` writes the `label_map.pbtxt` the Object Detection API expects, from a plain `{name: id}` dict — no hardcoded class list buried in a script.
2. **Annotation conversion**: `annotations.py` flattens the per-image JSON structure (one entry, multiple tagged boxes) into one CSV row per bounding box, converting `(x, y, w, h)` to `(xmin, ymin, xmax, ymax)`.
3. **TFRecord generation**: `tfrecords.py` groups the CSV by image filename, reads each image to get its true dimensions, normalizes box coordinates to `[0, 1]` as the API requires, and serializes a `tf.train.Example` per image. This intentionally builds the `tf.train.Example` directly against `tensorflow` rather than via `object_detection.utils.dataset_util`, so this step works without installing the full Object Detection API — only actual model training needs that.
4. **Pipeline configuration** (not executed): `pipeline_config.py` shows how the SSD MobileNet V2 FPN-Lite `pipeline.config` would be rewritten to point at this project's label map, TFRecords, and pretrained checkpoint for fine-tuning.

## Production Evolution

*(Proposed — the concrete next steps to complete this case study)*

1. Acquire or license a real annotated vehicle-image dataset (or run this pipeline against one already in hand).
2. Install the TensorFlow Object Detection API (`git clone tensorflow/models`, compile with `protoc`) and run `pipeline_config.py` against it.
3. Run the fine-tuning job (GPU recommended) and evaluate with the API's built-in COCO-style mAP metrics.
4. Only then would this case study report accuracy/mAP — as **Observed Results**, not before.

---

## Technology Stack

pandas, Pillow, TensorFlow (TFRecord serialization only), pytest. Model training additionally requires the TensorFlow Object Detection API (external, not pip-installable) and a GPU.

## Project Structure

```text
vehicle-object-detection/
├── src/vehicle_detection/
│   ├── config.py           # class map, env-var-driven paths
│   ├── label_map.py         # pbtxt generation
│   ├── annotations.py        # JSON -> CSV
│   ├── tfrecords.py           # CSV -> TFRecord
│   └── pipeline_config.py      # SSD fine-tuning config (requires Object Detection API)
└── tests/                        # unit + integration tests (synthetic fixtures)
```

## Installation

```bash
cd case-studies/vehicle-object-detection
pip install -r requirements.txt
```

## Usage

```python
from pathlib import Path
from vehicle_detection.label_map import write_label_map
from vehicle_detection.annotations import convert_json_file_to_csv
from vehicle_detection.tfrecords import write_tfrecords
from vehicle_detection import config

write_label_map(config.CLASSES, config.LABEL_MAP_PATH)
convert_json_file_to_csv(config.ANNOTATIONS_JSON, "data/labels.csv")
write_tfrecords("data/labels.csv", config.IMAGE_DIR, config.TRAIN_RECORD_PATH)
```

Paths are read from environment variables (see `config.py`) instead of being hardcoded to a Colab session.

## Testing

```bash
pytest tests/ -v
```

7 tests, including a real end-to-end test that writes a synthetic image, serializes it to an actual TFRecord via TensorFlow, and reads it back to verify the encoded bounding box and class label.

## Henao Intelligence

This case study demonstrates Henao Intelligence's Data Engineering discipline: build and verify the data pipeline as a first-class, tested deliverable, and draw an explicit line around what was actually run versus what is designed for the next stage — rather than presenting untrained-model capability as delivered.
