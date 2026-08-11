import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sign_language import data  # noqa: E402


def test_load_raw_csv_detects_comma_delimiter(tmp_path):
    csv_path = tmp_path / "comma.csv"
    csv_path.write_text("label,pixel1,pixel2\n1,10,20\n2,30,40\n")

    df = data.load_raw_csv(csv_path)

    assert list(df.columns) == ["label", "pixel1", "pixel2"]
    assert len(df) == 2


def test_load_raw_csv_detects_semicolon_delimiter(tmp_path):
    csv_path = tmp_path / "semicolon.csv"
    csv_path.write_text("label;pixel1;pixel2\n1;10;20\n2;30;40\n")

    df = data.load_raw_csv(csv_path)

    assert list(df.columns) == ["label", "pixel1", "pixel2"]
    assert len(df) == 2
