import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vehicle_detection.annotations import annotations_to_dataframe, convert_json_file_to_csv  # noqa: E402


SAMPLE_ANNOTATIONS = [
    {
        "image": "0001.jpg",
        "width": 640,
        "height": 480,
        "tags": [
            {"name": "carro", "pos": {"x": 10, "y": 20, "w": 100, "h": 80}},
            {"name": "motos", "pos": {"x": 200, "y": 50, "w": 40, "h": 60}},
        ],
    },
    {
        "image": "0002.jpg",
        "width": 320,
        "height": 240,
        "tags": [{"name": "carro", "pos": {"x": 0, "y": 0, "w": 50, "h": 50}}],
    },
]


def test_annotations_to_dataframe_flattens_boxes():
    df = annotations_to_dataframe(SAMPLE_ANNOTATIONS)

    assert len(df) == 3
    assert list(df.columns) == [
        "filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax",
    ]
    first = df.iloc[0]
    assert first["filename"] == "0001.jpg"
    assert first["class"] == "carro"
    assert first["xmin"] == 10
    assert first["xmax"] == 110  # x + w
    assert first["ymax"] == 100  # y + h


def test_convert_json_file_to_csv_round_trip(tmp_path):
    import json

    json_path = tmp_path / "annotations.json"
    json_path.write_text(json.dumps(SAMPLE_ANNOTATIONS))
    csv_path = tmp_path / "labels.csv"

    df = convert_json_file_to_csv(json_path, csv_path)

    assert csv_path.exists()
    assert len(df) == 3

    import pandas as pd

    reloaded = pd.read_csv(csv_path)
    assert len(reloaded) == 3
