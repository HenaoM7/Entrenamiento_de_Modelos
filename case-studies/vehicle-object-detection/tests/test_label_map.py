import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vehicle_detection.label_map import write_label_map  # noqa: E402


def test_write_label_map_contains_all_classes(tmp_path):
    output_path = tmp_path / "label_map.pbtxt"

    write_label_map({"carro": 1, "motos": 2}, output_path)

    content = output_path.read_text()
    assert "name:'carro'" in content
    assert "id:1" in content
    assert "name:'motos'" in content
    assert "id:2" in content
    assert content.count("item {") == 2
