"""Convert raw bts_2015_jan_nov.csv (65 unnamed columns) into a structured,
ML-ready dataset with proper column names, cleaned missing values,
and an optional baseline ML pipeline.
"""

from __future__ import annotations

import argparse
import os
from typing import Iterable

import numpy as np
import pandas as pd

DIV_FIELDS = (
    "AIRPORT",
    "WHEELS_ON",
    "TOTAL_GTIME",
    "LONGEST_GTIME",
    "WHEELS_OFF",
    "TAIL_NUM",
)

RAW_COLUMNS: list[str] = [
    "CARRIER",
    "FLIGHT_NUMBER",
    "ORIGIN",
    "DEST",
    "FL_DATE",
    "DAY_OF_WEEK",
    "OAG_DEP_TIME",
    "CRS_DEP_TIME",
    "DEP_TIME",
    "OAG_ARR_TIME",
    "CRS_ARR_TIME",
    "ARR_TIME",
    "OAG_CRS_DEP_DIFF",
    "OAG_CRS_ARR_DIFF",
    "CRS_ELAPSED_TIME",
    "ACTUAL_ELAPSED_TIME",
    "DEP_DELAY",
    "ARR_DELAY",
    "ARR_MINUS_DEP_DELAY",
    "WHEELS_OFF",
    "WHEELS_ON",
    "TAIL_NUM",
    "TAXI_OUT",
    "TAXI_IN",
    "AIR_TIME",
    "CANCELLATION_CODE",
    "CARRIER_DELAY",
    "WEATHER_DELAY",
    "NAS_DELAY",
    "SECURITY_DELAY",
    "LATE_AIRCRAFT_DELAY",
    "FIRST_DEP_TIME",
    "TOTAL_ADD_GTIME",
    "LONGEST_ADD_GTIME",
    "DIV_AIRPORT_LANDINGS",
    *[f"DIV{i}_{field}" for i in range(1, 6) for field in DIV_FIELDS],
]

# Columns recorded only after departure/arrival — exclude when predicting pre-flight delays.
POST_DEPARTURE_COLUMNS = [
    "DEP_TIME",
    "ARR_TIME",
    "ACTUAL_ELAPSED_TIME",
    "DEP_DELAY",
    "ARR_DELAY",
    "ARR_MINUS_DEP_DELAY",
    "WHEELS_OFF",
    "WHEELS_ON",
    "TAXI_OUT",
    "TAXI_IN",
    "AIR_TIME",
    "CANCELLATION_CODE",
    "CARRIER_DELAY",
    "WEATHER_DELAY",
    "NAS_DELAY",
    "SECURITY_DELAY",
    "LATE_AIRCRAFT_DELAY",
    "FIRST_DEP_TIME",
    "TOTAL_ADD_GTIME",
    "LONGEST_ADD_GTIME",
    "DIV_AIRPORT_LANDINGS",
]

ACTUAL_EXECUTION_COLS = [
    "DEP_TIME",
    "ARR_TIME",
    "ACTUAL_ELAPSED_TIME",
    "DEP_DELAY",
    "ARR_DELAY",
    "ARR_MINUS_DEP_DELAY",
    "WHEELS_OFF",
    "WHEELS_ON",
    "TAXI_OUT",
    "TAXI_IN",
    "AIR_TIME",
]

NUMERIC_COLS = [
    "FLIGHT_NUMBER",
    "DAY_OF_WEEK",
    "OAG_DEP_TIME",
    "CRS_DEP_TIME",
    "DEP_TIME",
    "OAG_ARR_TIME",
    "CRS_ARR_TIME",
    "ARR_TIME",
    "OAG_CRS_DEP_DIFF",
    "OAG_CRS_ARR_DIFF",
    "CRS_ELAPSED_TIME",
    "ACTUAL_ELAPSED_TIME",
    "DEP_DELAY",
    "ARR_DELAY",
    "ARR_MINUS_DEP_DELAY",
    "WHEELS_OFF",
    "WHEELS_ON",
    "TAXI_OUT",
    "TAXI_IN",
    "AIR_TIME",
    "CARRIER_DELAY",
    "WEATHER_DELAY",
    "NAS_DELAY",
    "SECURITY_DELAY",
    "LATE_AIRCRAFT_DELAY",
    "FIRST_DEP_TIME",
    "TOTAL_ADD_GTIME",
    "LONGEST_ADD_GTIME",
    "DIV_AIRPORT_LANDINGS",
]

ML_COLUMNS = [
    "YEAR",
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "CARRIER",
    "FLIGHT_NUMBER",
    "TAIL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_DEP_HOUR",
    "CRS_DEP_MIN_OF_DAY",
    "CRS_ARR_TIME",
    "CRS_ARR_HOUR",
    "CRS_ARR_MIN_OF_DAY",
    "CRS_ELAPSED_TIME",
    "DEP_TIME",
    "DEP_DELAY",
    "TAXI_OUT",
    "WHEELS_OFF",
    "WHEELS_ON",
    "TAXI_IN",
    "AIR_TIME",
    "ACTUAL_ELAPSED_TIME",
    "ARR_TIME",
    "ARR_DELAY",
    "CANCELLED",
    "CANCELLATION_CODE",
    "DIVERTED",
    "DIV_AIRPORT_LANDINGS",
    "CARRIER_DELAY",
    "WEATHER_DELAY",
    "NAS_DELAY",
    "SECURITY_DELAY",
    "LATE_AIRCRAFT_DELAY",
    "IS_DELAYED_15",
]


def hhmm_to_hour_and_minutes(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Convert BTS HHMM integers (e.g. 900, 2400) into hour (0-23) and minutes-of-day."""
    valid = series.where((series > 0) & (series <= 2400))
    hours = (valid // 100) % 24
    mins = (valid // 100) * 60 + (valid % 100)
    mins = mins.where(mins < 1440, 0)
    return hours.astype("Int64"), mins.astype("Int64")


def clean_chunk(df: pd.DataFrame, keep_all_columns: bool = False) -> pd.DataFrame:
    """Assign proper types, parse date/time fields, and turn raw BTS sentinel 0s into NaN."""
    for col in ("CARRIER", "ORIGIN", "DEST", "TAIL_NUM", "CANCELLATION_CODE"):
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA)

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse YYYYMMDD flight date
    fl_date = df["FL_DATE"].astype("string").str.strip()
    df["YEAR"] = pd.to_numeric(fl_date.str.slice(0, 4), errors="coerce").astype("Int64")
    df["MONTH"] = pd.to_numeric(fl_date.str.slice(4, 6), errors="coerce").astype("Int64")
    df["DAY"] = pd.to_numeric(fl_date.str.slice(6, 8), errors="coerce").astype("Int64")

    # Explicit status flags
    df["CANCELLED"] = df["CANCELLATION_CODE"].notna().astype("int8")
    df["DIVERTED"] = (df["DIV_AIRPORT_LANDINGS"].fillna(0) > 0).astype("int8")

    # Cancelled flights store 0 in actual flight execution fields -> mark missing
    cancelled_mask = df["CANCELLED"] == 1
    df.loc[cancelled_mask, ACTUAL_EXECUTION_COLS] = np.nan

    # Diverted flights that never reached destination (e.g. DIV_AIRPORT_LANDINGS == 9)
    # also store 0 for arrival/elapsed metrics
    unreached_mask = (df["DIVERTED"] == 1) & (df["ARR_TIME"].fillna(0) == 0)
    df.loc[unreached_mask, ["ARR_TIME", "ACTUAL_ELAPSED_TIME", "ARR_DELAY", "AIR_TIME", "TAXI_IN", "WHEELS_ON"]] = np.nan

    # Numeric hour & minute-of-day features for scheduled departure/arrival
    df["CRS_DEP_HOUR"], df["CRS_DEP_MIN_OF_DAY"] = hhmm_to_hour_and_minutes(df["CRS_DEP_TIME"])
    df["CRS_ARR_HOUR"], df["CRS_ARR_MIN_OF_DAY"] = hhmm_to_hour_and_minutes(df["CRS_ARR_TIME"])

    # Binary ML target: arrival delay >= 15 minutes (NA when cancelled or unreached)
    df["IS_DELAYED_15"] = pd.Series(pd.NA, index=df.index, dtype="Int8")
    valid_arr = df["ARR_DELAY"].notna() & (df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)
    df.loc[valid_arr, "IS_DELAYED_15"] = (df.loc[valid_arr, "ARR_DELAY"] >= 15).astype("Int8")

    if keep_all_columns:
        return df

    return df[ML_COLUMNS]


def convert_csv(
    src_csv: str,
    out_csv: str,
    chunksize: int = 500_000,
    keep_all_columns: bool = False,
    max_rows: int | None = None,
) -> int:
    """Stream raw BTS CSV in chunks and write a structured CSV with headers."""
    if os.path.exists(out_csv):
        os.remove(out_csv)

    total_rows = 0
    chunks: Iterable[pd.DataFrame] = pd.read_csv(
        src_csv,
        header=None,
        names=RAW_COLUMNS,
        dtype=str,
        chunksize=chunksize,
        nrows=max_rows,
    )

    for idx, chunk in enumerate(chunks):
        cleaned = clean_chunk(chunk, keep_all_columns=keep_all_columns)
        cleaned.to_csv(out_csv, mode="a", header=(idx == 0), index=False)
        total_rows += len(cleaned)
        print(f"Processed chunk {idx + 1}: {total_rows:,} rows written...")

    print(f"Done! Structured dataset saved to {out_csv} ({total_rows:,} rows).")
    return total_rows


def run_ml_baseline(structured_csv: str, sample_rows: int = 500_000) -> None:
    """Example ML pipeline predicting IS_DELAYED_15 using only pre-flight features."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import classification_report, roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder

    print(f"\nLoading up to {sample_rows:,} rows from {structured_csv} for ML baseline...")
    df = pd.read_csv(structured_csv, nrows=sample_rows)

    # Predict delay only on operated, non-diverted flights with a known target
    df = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0) & df["IS_DELAYED_15"].notna()].copy()

    cat_features = ["CARRIER", "ORIGIN", "DEST"]
    num_features = [
        "MONTH",
        "DAY",
        "DAY_OF_WEEK",
        "CRS_DEP_HOUR",
        "CRS_DEP_MIN_OF_DAY",
        "CRS_ARR_HOUR",
        "CRS_ARR_MIN_OF_DAY",
        "CRS_ELAPSED_TIME",
    ]
    features = cat_features + num_features

    # Time-based split: earlier 80% of rows train, latest 20% test (or split by MONTH)
    df = df.sort_values(["MONTH", "DAY", "CRS_DEP_MIN_OF_DAY"]).reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = df.iloc[:split_idx][features], df.iloc[split_idx:][features]
    y_train = df.iloc[:split_idx]["IS_DELAYED_15"].astype(int)
    y_test = df.iloc[split_idx:]["IS_DELAYED_15"].astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
                cat_features,
            ),
            ("num", SimpleImputer(strategy="median"), num_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "clf",
                HistGradientBoostingClassifier(
                    categorical_features=[0, 1, 2],
                    max_iter=150,
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    if y_test.nunique() > 1:
        print(f"ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
    print(classification_report(y_test, preds, digits=3))


EXCEL_MAX_DATA_ROWS = 1_048_575  # Excel limit is 1,048,576 rows including header


def export_to_excel(
    structured_csv: str,
    out_xlsx: str,
    max_rows: int = EXCEL_MAX_DATA_ROWS,
    split_sheets: bool = False,
    chunksize: int = 100_000,
) -> int:
    """Stream structured CSV into an Excel (.xlsx) workbook using write_only mode."""
    from openpyxl import Workbook

    if not os.path.exists(structured_csv):
        raise FileNotFoundError(
            f"Structured CSV not found: {structured_csv}. Run without --skip-csv first."
        )

    wb = Workbook(write_only=True)
    sheet_idx = 1
    ws = wb.create_sheet(title="flights" if not split_sheets else f"flights_{sheet_idx}")
    rows_in_sheet = 0
    total_written = 0
    header_cols: list[str] | None = None

    row_limit = None if split_sheets else min(max_rows, EXCEL_MAX_DATA_ROWS)
    chunks = pd.read_csv(structured_csv, chunksize=chunksize, nrows=row_limit, low_memory=False)

    for chunk in chunks:
        if header_cols is None:
            header_cols = list(chunk.columns)
            ws.append(header_cols)

        # Replace NaN/NA with None so openpyxl writes clean empty cells
        chunk = chunk.astype(object).where(pd.notna(chunk), None)
        for row in chunk.itertuples(index=False, name=None):
            if split_sheets and rows_in_sheet >= EXCEL_MAX_DATA_ROWS:
                sheet_idx += 1
                ws = wb.create_sheet(title=f"flights_{sheet_idx}")
                ws.append(header_cols)
                rows_in_sheet = 0

            ws.append(row)
            rows_in_sheet += 1
            total_written += 1

        print(f"Excel export progress: {total_written:,} rows written...")

    wb.save(out_xlsx)
    print(f"Done! Excel file saved to {out_xlsx} ({total_written:,} data rows).")
    return total_written


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Convert raw BTS CSV to structured ML dataset.")
    parser.add_argument(
        "--input",
        default=os.path.join(base_dir, "bts_2015_jan_nov.csv"),
        help="Path to raw headerless BTS CSV.",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(base_dir, "bts_2015_structured.csv"),
        help="Path for structured output CSV.",
    )
    parser.add_argument("--chunksize", type=int, default=500_000)
    parser.add_argument(
        "--keep-all-columns",
        action="store_true",
        help="Keep all 65 raw columns plus derived columns instead of the 36 ML columns.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row limit for quick testing (e.g., 200000).",
    )
    parser.add_argument(
        "--skip-csv",
        action="store_true",
        help="Skip CSV conversion if --output already exists.",
    )
    parser.add_argument(
        "--excel",
        nargs="?",
        const=os.path.join(base_dir, "flight_dataset_1.xlsx"),
        default=None,
        help="Export structured dataset to Excel (defaults to flight_dataset_1.xlsx).",
    )
    parser.add_argument(
        "--excel-rows",
        type=int,
        default=EXCEL_MAX_DATA_ROWS,
        help="Max data rows for single-sheet Excel export (max 1,048,575).",
    )
    parser.add_argument(
        "--excel-split-sheets",
        action="store_true",
        help="Write all rows to Excel by splitting across multiple sheets (1,048,575 rows each).",
    )
    parser.add_argument(
        "--run-ml",
        action="store_true",
        help="Also train and evaluate a baseline HistGradientBoostingClassifier after conversion.",
    )
    parser.add_argument("--ml-sample-rows", type=int, default=500_000)
    args = parser.parse_args()

    if not args.skip_csv:
        convert_csv(
            src_csv=args.input,
            out_csv=args.output,
            chunksize=args.chunksize,
            keep_all_columns=args.keep_all_columns,
            max_rows=args.max_rows,
        )

    if args.excel:
        export_to_excel(
            structured_csv=args.output,
            out_xlsx=args.excel,
            max_rows=args.excel_rows,
            split_sheets=args.excel_split_sheets,
        )

    if args.run_ml:
        run_ml_baseline(args.output, sample_rows=args.ml_sample_rows)


if __name__ == "__main__":
    main()
