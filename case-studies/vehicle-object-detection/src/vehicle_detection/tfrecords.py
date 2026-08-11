"""Build TFRecord files from the annotation CSV for TF Object Detection API training.

Unlike the original Colab script, ``tf.train.Example`` protos are built
directly against ``tensorflow`` rather than via
``object_detection.utils.dataset_util`` — that convenience wrapper lives in
the (separately installed) TensorFlow Object Detection API repository and
isn't required just to serialize a TFRecord. Only the training step
(``pipeline_config.py``) needs that full API.
"""

from collections import namedtuple
from pathlib import Path

import pandas as pd

from . import config


def class_text_to_int(row_label: str, class_map: dict[str, int] = config.CLASSES) -> int | None:
    return class_map.get(row_label)


def split_by_filename(df: pd.DataFrame):
    """Group annotation rows by image filename."""
    data = namedtuple("data", ["filename", "object"])
    grouped = df.groupby("filename")
    return [data(filename, grouped.get_group(filename)) for filename in grouped.groups]


def create_tf_example(group, image_dir: Path):
    import tensorflow as tf
    from PIL import Image

    image_path = Path(image_dir) / group.filename
    with tf.io.gfile.GFile(str(image_path), "rb") as fid:
        encoded_jpg = fid.read()

    with Image.open(image_path) as image:
        width, height = image.size

    xmins, xmaxs, ymins, ymaxs = [], [], [], []
    classes_text, classes = [], []

    for _, row in group.object.iterrows():
        xmins.append(row["xmin"] / width)
        xmaxs.append(row["xmax"] / width)
        ymins.append(row["ymin"] / height)
        ymaxs.append(row["ymax"] / height)
        classes_text.append(row["class"].encode("utf8"))
        classes.append(class_text_to_int(row["class"]))

    def _int64_feature(values):
        if not isinstance(values, list):
            values = [values]
        return tf.train.Feature(int64_list=tf.train.Int64List(value=values))

    def _bytes_feature(values):
        if not isinstance(values, list):
            values = [values]
        return tf.train.Feature(bytes_list=tf.train.BytesList(value=values))

    def _float_feature(values):
        return tf.train.Feature(float_list=tf.train.FloatList(value=values))

    feature = {
        "image/height": _int64_feature(height),
        "image/width": _int64_feature(width),
        "image/filename": _bytes_feature(group.filename.encode("utf8")),
        "image/source_id": _bytes_feature(group.filename.encode("utf8")),
        "image/encoded": _bytes_feature(encoded_jpg),
        "image/format": _bytes_feature(b"jpg"),
        "image/object/bbox/xmin": _float_feature(xmins),
        "image/object/bbox/xmax": _float_feature(xmaxs),
        "image/object/bbox/ymin": _float_feature(ymins),
        "image/object/bbox/ymax": _float_feature(ymaxs),
        "image/object/class/text": _bytes_feature(classes_text),
        "image/object/class/label": _int64_feature(classes),
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))


def write_tfrecords(csv_path: Path, image_dir: Path, output_path: Path) -> Path:
    import tensorflow as tf

    df = pd.read_csv(csv_path)
    grouped = split_by_filename(df)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tf.io.TFRecordWriter(str(output_path)) as writer:
        for group in grouped:
            tf_example = create_tf_example(group, image_dir)
            writer.write(tf_example.SerializeToString())

    return output_path
