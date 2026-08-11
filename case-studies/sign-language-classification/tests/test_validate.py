import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sign_language import config, validate  # noqa: E402


def _make_row(label="1", pixel1="10"):
    row = {config.LABEL_COLUMN: label}
    row[config.PIXEL_COLUMNS[0]] = pixel1
    for col in config.PIXEL_COLUMNS[1:]:
        row[col] = "0"
    return row


def test_validate_and_clean_drops_corrupted_and_duplicate_rows():
    rows = [
        _make_row(label="1", pixel1="10"),
        _make_row(label="1", pixel1="10"),  # exact duplicate of row above
        _make_row(label="garbled", pixel1="garbled"),  # corrupted ingestion row
        _make_row(label="2", pixel1="20"),
    ]
    df = pd.DataFrame(rows)

    cleaned, report = validate.validate_and_clean(df)

    assert report.total_rows == 4
    assert report.corrupted_rows == 1
    assert report.duplicate_rows == 1
    assert report.clean_rows == 2
    assert len(cleaned) == 2
    assert set(cleaned[config.LABEL_COLUMN]) == {1, 2}
    assert cleaned[config.LABEL_COLUMN].dtype.kind == "i"


def test_validate_and_clean_handles_all_clean_input():
    rows = [_make_row(label=str(i), pixel1=str(i * 10)) for i in range(5)]
    df = pd.DataFrame(rows)

    cleaned, report = validate.validate_and_clean(df)

    assert report.corrupted_rows == 0
    assert report.duplicate_rows == 0
    assert report.clean_rows == 5
    assert len(cleaned) == 5
