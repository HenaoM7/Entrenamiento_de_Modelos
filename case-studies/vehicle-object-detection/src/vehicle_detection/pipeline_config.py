"""Edit an SSD MobileNet ``pipeline.config`` for fine-tuning on this dataset.

Requires the TensorFlow Object Detection API (``tensorflow/models/research``,
built with ``protoc``) to be installed separately — it is a large,
non-pip-installable dependency, so the import is deferred to call time
rather than pulled in at module import. This is the one piece of the
pipeline that was not executed as part of this case study (see the README's
IMPLEMENTED / DEMONSTRATED / PROPOSED breakdown).
"""

from pathlib import Path

from . import config


def configure_ssd_pipeline(
    source_pipeline_config: Path,
    target_pipeline_config: Path,
    num_classes: int = len(config.CLASSES),
    batch_size: int = config.BATCH_SIZE,
    fine_tune_checkpoint: Path = config.PRETRAINED_CHECKPOINT_DIR,
    label_map_path: Path = config.LABEL_MAP_PATH,
    train_record_path: Path = config.TRAIN_RECORD_PATH,
    test_record_path: Path = config.TEST_RECORD_PATH,
):
    """Rewrite an SSD pipeline.config to point at this project's data/checkpoint."""
    import tensorflow as tf
    from google.protobuf import text_format
    from object_detection.protos import pipeline_pb2

    pipeline_config = pipeline_pb2.TrainEvalPipelineConfig()
    with tf.io.gfile.GFile(str(source_pipeline_config), "r") as f:
        text_format.Merge(f.read(), pipeline_config)

    pipeline_config.model.ssd.num_classes = num_classes
    pipeline_config.train_config.batch_size = batch_size
    pipeline_config.train_config.fine_tune_checkpoint = str(fine_tune_checkpoint)
    pipeline_config.train_config.fine_tune_checkpoint_type = "detection"

    pipeline_config.train_input_reader.label_map_path = str(label_map_path)
    pipeline_config.train_input_reader.tf_record_input_reader.input_path[0] = str(train_record_path)

    pipeline_config.eval_input_reader[0].label_map_path = str(label_map_path)
    pipeline_config.eval_input_reader[0].tf_record_input_reader.input_path[0] = str(test_record_path)

    target_pipeline_config = Path(target_pipeline_config)
    target_pipeline_config.parent.mkdir(parents=True, exist_ok=True)
    with tf.io.gfile.GFile(str(target_pipeline_config), "wb") as f:
        f.write(text_format.MessageToString(pipeline_config))

    return target_pipeline_config
