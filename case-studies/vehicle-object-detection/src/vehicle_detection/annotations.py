"""Convert the source JSON annotation format into a Pascal-VOC style CSV.

Source schema (one object per image entry)::

    [
      {
        "image": "0001.jpg",
        "width": 640,
        "height": 480,
        "tags": [
          {"name": "carro", "pos": {"x": 10, "y": 20, "w": 100, "h": 80}}
        ]
      },
      ...
    ]

This module has no TensorFlow dependency, unlike ``tfrecords.py``, so it
can be unit tested without installing the Object Detection API.
"""

import json
from pathlib import Path

import pandas as pd

CSV_COLUMNS = ["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]


def annotations_to_dataframe(annotations: list[dict]) -> pd.DataFrame:
    """Flatten per-image annotation entries into one row per bounding box."""
    rows = []
    for entry in annotations:
        width, height, image = entry["width"], entry["height"], entry["image"]
        for tag in entry["tags"]:
            pos = tag["pos"]
            xmin, ymin = pos["x"], pos["y"]
            xmax, ymax = pos["x"] + pos["w"], pos["y"] + pos["h"]
            rows.append((image, width, height, tag["name"], xmin, ymin, xmax, ymax))

    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def convert_json_file_to_csv(json_path: Path, csv_path: Path) -> pd.DataFrame:
    with open(json_path) as f:
        annotations = json.load(f)

    df = annotations_to_dataframe(annotations)
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df
