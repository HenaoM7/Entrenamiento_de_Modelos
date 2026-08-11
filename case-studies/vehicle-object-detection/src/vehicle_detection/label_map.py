"""Generate a TensorFlow Object Detection API label_map.pbtxt file."""

from pathlib import Path


def write_label_map(classes: dict[str, int], output_path: Path) -> Path:
    """Write a ``label_map.pbtxt`` mapping class names to integer ids."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        for name, class_id in classes.items():
            f.write("item {\n")
            f.write(f"\tname:'{name}'\n")
            f.write(f"\tid:{class_id}\n")
            f.write("}\n")

    return output_path
