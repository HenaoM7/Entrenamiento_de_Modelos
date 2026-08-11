"""Data quality validation and cleaning.

These checks were derived from actually inspecting the raw dataset
(see the case study README's Data Audit section) rather than assumed
in advance: it contains a small number of corrupted rows and duplicates.
"""

from dataclasses import dataclass

import pandas as pd

from . import config


@dataclass
class DataQualityReport:
    total_rows: int
    corrupted_rows: int
    duplicate_rows: int
    null_rows: int
    clean_rows: int

    def as_dict(self) -> dict:
        return {
            "total_rows": self.total_rows,
            "corrupted_rows": self.corrupted_rows,
            "duplicate_rows": self.duplicate_rows,
            "null_rows": self.null_rows,
            "clean_rows": self.clean_rows,
        }


def _numeric_mask(df: pd.DataFrame) -> pd.Series:
    return df[config.LABEL_COLUMN].astype(str).str.match(r"^-?\d+(\.\d+)?$") & df[
        config.PIXEL_COLUMNS[0]
    ].astype(str).str.match(r"^-?\d+(\.\d+)?$")


def validate_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate raw rows and return a cleaned DataFrame plus a report.

    A row is dropped if: its label/pixel values aren't numeric (corrupted
    ingestion), it is an exact duplicate of another row, or it contains
    null values. Numeric columns are cast to int after cleaning.
    """
    total_rows = len(df)

    numeric_mask = _numeric_mask(df)
    corrupted_rows = int((~numeric_mask).sum())
    df = df[numeric_mask].copy()

    df = df.astype({col: "int64" for col in [config.LABEL_COLUMN, *config.PIXEL_COLUMNS]})

    null_rows = int(df.isnull().any(axis=1).sum())
    df = df.dropna()

    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates()

    report = DataQualityReport(
        total_rows=total_rows,
        corrupted_rows=corrupted_rows,
        duplicate_rows=duplicate_rows,
        null_rows=null_rows,
        clean_rows=len(df),
    )
    return df.reset_index(drop=True), report
