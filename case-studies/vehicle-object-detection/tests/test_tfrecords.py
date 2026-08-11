import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vehicle_detection.tfrecords import (  # noqa: E402
    class_text_to_int,
    split_by_filename,
    write_tfrecords,
)


def test_class_text_to_int_known_classes():
    assert class_text_to_int("carro") == 1
    assert class_text_to_int("motos") == 2


def test_class_text_to_int_unknown_class_returns_none():
    assert class_text_to_int("bicicleta") is None


def test_split_by_filename_groups_rows_per_image():
    df = pd.DataFrame(
        {
            "filename": ["a.jpg", "a.jpg", "b.jpg"],
            "class": ["carro", "motos", "carro"],
        }
    )

    groups = split_by_filename(df)

    assert {g.filename for g in groups} == {"a.jpg", "b.jpg"}
    a_group = next(g for g in groups if g.filename == "a.jpg")
    assert len(a_group.object) == 2


def test_write_tfrecords_end_to_end(tmp_path):
    """Generate a real TFRecord from a synthetic image and read it back."""
    tf = pytest.importorskip("tensorflow")
    from PIL import Image

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.new("RGB", (64, 48), color=(255, 0, 0)).save(image_dir / "sample.jpg")

    csv_path = tmp_path / "labels.csv"
    pd.DataFrame(
        [{
            "filename": "sample.jpg", "width": 64, "height": 48, "class": "carro",
            "xmin": 5, "ymin": 5, "xmax": 30, "ymax": 25,
        }]
    ).to_csv(csv_path, index=False)

    output_path = tmp_path / "out.record"
    write_tfrecords(csv_path, image_dir, output_path)

    assert output_path.exists()

    dataset = tf.data.TFRecordDataset(str(output_path))
    records = list(dataset)
    assert len(records) == 1

    example = tf.train.Example()
    example.ParseFromString(records[0].numpy())
    assert example.features.feature["image/width"].int64_list.value[0] == 64
    assert example.features.feature["image/object/class/label"].int64_list.value[0] == 1
