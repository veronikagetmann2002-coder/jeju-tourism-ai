"""Non-destructive overview of the original Jeju Excel workbooks.

Run from repository root: python -m src.data_check
"""
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    files = sorted(RAW.glob("*.xlsx"))
    if not files:
        print(f"No Excel files found in {RAW}. Download the four source files first.")
        return
    for file in files:
        print(f"\n=== {file.name} ===")
        with pd.ExcelFile(file) as book:
            for sheet in book.sheet_names:
                df = pd.read_excel(book, sheet_name=sheet)
                print(f"Sheet: {sheet} | Rows: {len(df):,} | Columns: {len(df.columns)}")
                print("Columns:", ", ".join(map(str, df.columns)))
                null_counts = df.isna().sum()
                print("Missing cells:", int(null_counts.sum()))
                for col in df.columns:
                    colname = str(col).lower()
                    if "date" in colname or "날짜" in colname or "일자" in colname:
                        dates = pd.to_datetime(df[col], errors="coerce")
                        if dates.notna().any():
                            print(f"Date range [{col}]: {dates.min().date()} to {dates.max().date()}")


if __name__ == "__main__":
    main()
