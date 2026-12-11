"""Data validation for AfriSenti splits: schema, label set, empty texts and split sizes.

A truncated download or a changed upstream format stops the pipeline before training.
"""
from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column

from .data import LABELS

MIN_ROWS = {"train": 1000, "dev": 200, "test": 400}


def split_schema(split: str | None = None) -> pa.DataFrameSchema:
    checks = []
    if split in MIN_ROWS:
        n = MIN_ROWS[split]
        checks.append(Check(lambda df: len(df) >= n, error=f"{split}: expected >= {n} rows"))
    checks.append(Check(lambda df: df["label"].nunique() == len(LABELS),
                        error="every sentiment class must be present"))
    return pa.DataFrameSchema({
        "text": Column(str, [Check.str_length(min_value=2, max_value=2000)]),
        "label": Column(str, Check.isin(list(LABELS))),
    }, checks=checks, strict=True)


def validate_split(df: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    """Raises `pandera.errors.SchemaErrors` listing every problem found."""
    return split_schema(split).validate(df, lazy=True)
