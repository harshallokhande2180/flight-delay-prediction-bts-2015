"""Preprocess bts_2015_structured.csv into an ML-ready dataset (bts_2015_preprocessed.csv).

Steps performed:
1. Load bts_2015_structured.csv in chunks.
2. Keep only operated, non-diverted flights with valid arrival delay target (IS_DELAYED_15).
3. Remove leakage columns (post-departure fields) and handle missing / invalid values.
4. Engineer pre-flight numerical, cyclical time, and airport/carrier features.
5. Save the clean, preprocessed dataset to bts_2015_preprocessed.csv.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

PREFLIGHT_RAW_COLUMNS = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_HOUR",
    "CRS_DEP_MIN_OF_DAY",
    "CRS_ARR_HOUR",
    "CRS_ARR_MIN_OF_DAY",
    "CRS_ELAPSED_TIME",
    "CANCELLED",
    "DIVERTED",
    "IS_DELAYED_15",
]

OUTPUT_COLUMNS = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "IS_WEEKEND",
    "CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_HOUR",
    "CRS_DEP_MIN_OF_DAY",
    "CRS_ARR_HOUR",
    "CRS_ARR_MIN_OF_DAY",
    "CRS_ELAPSED_TIME",
    "DEP_MIN_SIN",
    "DEP_MIN_COS",
    "ARR_MIN_SIN",
    "ARR_MIN_COS",
    "MONTH_SIN",
    "MONTH_COS",
    "DOW_SIN",
    "DOW_COS",
    "IS_DELAYED_15",
]


def add_cyclical_encoding(
    df: pd.DataFrame, col: str, period: float, prefix: str, offset: int = 0
) -> None:
    """Add sine and cosine cyclical features for periodic numeric columns."""
    radians = 2.0 * np.pi * ((df[col].astype(float) - offset) / period)
    df[f"{prefix}_SIN"] = np.sin(radians).round(6)
    df[f"{prefix}_COS"] = np.cos(radians).round(6)


def preprocess_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Filter valid flights, handle missing values, and engineer pre-flight ML features."""
    # 1. Keep only operated, non-diverted flights with known delay target
    mask = (
        (chunk["CANCELLED"] == 0)
        & (chunk["DIVERTED"] == 0)
        & chunk["IS_DELAYED_15"].notna()
    )
    df = chunk.loc[mask].copy()
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    # 2. Clean categorical values and drop rows missing core identifiers
    for col in ("CARRIER", "ORIGIN", "DEST"):
        df[col] = df[col].astype("string").str.strip()
        df = df[df[col].notna() & (df[col] != "")]

    # 3. Coerce numeric columns and drop invalid / missing scheduled times
    numeric_cols = [
        "MONTH",
        "DAY",
        "DAY_OF_WEEK",
        "CRS_DEP_HOUR",
        "CRS_DEP_MIN_OF_DAY",
        "CRS_ARR_HOUR",
        "CRS_ARR_MIN_OF_DAY",
        "CRS_ELAPSED_TIME",
        "IS_DELAYED_15",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=numeric_cols)
    df = df[df["CRS_ELAPSED_TIME"] > 0].copy()

    # Cast integer columns cleanly
    for col in numeric_cols:
        df[col] = df[col].astype(int)

    # 4. Feature engineering (leak-free, strictly known before departure)
    df["IS_WEEKEND"] = df["DAY_OF_WEEK"].isin([6, 7]).astype(int)
    add_cyclical_encoding(df, "CRS_DEP_MIN_OF_DAY", 1440.0, "DEP_MIN")
    add_cyclical_encoding(df, "CRS_ARR_MIN_OF_DAY", 1440.0, "ARR_MIN")
    add_cyclical_encoding(df, "MONTH", 12.0, "MONTH", offset=1)
    add_cyclical_encoding(df, "DAY_OF_WEEK", 7.0, "DOW", offset=1)

    return df[OUTPUT_COLUMNS]


def preprocess_dataset(
    src_csv: str,
    out_csv: str,
    chunksize: int = 250_000,
    max_rows: int | None = None,
) -> int:
    """Stream bts_2015_structured.csv, preprocess each chunk, and save bts_2015_preprocessed.csv."""
    if not os.path.exists(src_csv):
        raise FileNotFoundError(f"Structured dataset not found: {src_csv}")

    if os.path.exists(out_csv):
        os.remove(out_csv)

    total_in = 0
    total_out = 0
    wrote_header = False

    chunks = pd.read_csv(
        src_csv,
        usecols=PREFLIGHT_RAW_COLUMNS,
        chunksize=chunksize,
        nrows=max_rows,
        low_memory=False,
    )

    for idx, chunk in enumerate(chunks):
        total_in += len(chunk)
        processed = preprocess_chunk(chunk)
        if not processed.empty:
            processed.to_csv(out_csv, mode="a", header=not wrote_header, index=False)
            wrote_header = True
            total_out += len(processed)
        print(
            f"Chunk {idx + 1}: read {total_in:,} rows -> kept {total_out:,} clean ML rows"
        )

    print(f"\nPreprocessing complete! Saved {total_out:,} rows to {out_csv}.")
    return total_out


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="Preprocess bts_2015_structured.csv into bts_2015_preprocessed.csv."
    )
    parser.add_argument(
        "--input",
        default=os.path.join(base_dir, "bts_2015_structured.csv"),
        help="Path to structured input CSV.",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(base_dir, "bts_2015_preprocessed.csv"),
        help="Path to preprocessed output CSV.",
    )
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row limit when reading input CSV.",
    )
    args = parser.parse_args()

    preprocess_dataset(
        src_csv=args.input,
        out_csv=args.output,
        chunksize=args.chunksize,
        max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()
