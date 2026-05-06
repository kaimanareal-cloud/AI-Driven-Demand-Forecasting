"""Data loading, cleaning, and merging utilities."""

from pathlib import Path
import re

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


def standardize_columns(df):
    df = df.copy()
    df.columns = (
        pd.Series(df.columns)
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[^0-9a-zA-Z]+", "_", regex=True)
        .str.strip("_")
    )
    return df


def load_sales_data(
    sales_path=PROCESSED_DIR / "sales_train_validation.csv",
    calendar_path=PROCESSED_DIR / "calendar.csv",
    prices_path=PROCESSED_DIR / "sell_prices.csv",
    store_id="CA_1",
    category="FOODS",
    max_items=300,
):
    """Load M5-style daily sales and merge calendar and sell price data."""
    sales = standardize_columns(pd.read_csv(sales_path))
    calendar = standardize_columns(pd.read_csv(calendar_path, parse_dates=["date"]))
    prices = standardize_columns(pd.read_csv(prices_path))

    if store_id:
        sales = sales[sales["store_id"].eq(store_id)]
    if category:
        sales = sales[sales["cat_id"].eq(category)]
    if max_items:
        top_items = sales["item_id"].drop_duplicates().head(max_items)
        sales = sales[sales["item_id"].isin(top_items)]

    day_cols = [c for c in sales.columns if re.fullmatch(r"d_\d+", c)]
    id_cols = [c for c in sales.columns if c not in day_cols]
    df = sales.melt(id_vars=id_cols, value_vars=day_cols, var_name="d", value_name="sales")
    df = df.merge(calendar, on="d", how="left")
    df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M")
    return df.sort_values(["item_id", "date"]).reset_index(drop=True)


def load_census_retail_data(path=RAW_DIR / "mrtssales92-present.xlsx"):
    """Load monthly Census retail sales totals from the multi-sheet workbook."""
    rows = []
    xls = pd.ExcelFile(path)
    for sheet in xls.sheet_names:
        if not re.fullmatch(r"\d{4}", str(sheet)):
            continue
        raw = pd.read_excel(path, sheet_name=sheet, header=None)
        mask = raw.iloc[:, 1].astype(str).str.strip().eq("Retail and food services sales, total")
        if not mask.any():
            continue
        values = raw.loc[mask].iloc[0, 2:14]
        months = pd.date_range(f"{sheet}-01-01", periods=len(values), freq="MS")
        for month, value in zip(months, values):
            rows.append({"month": month.to_period("M"), "retail_sales_total": pd.to_numeric(value, errors="coerce")})
    return pd.DataFrame(rows).dropna().sort_values("month").drop_duplicates("month")


def load_income_data(path=RAW_DIR / "Table.csv"):
    """Load BEA disposable personal income from Table 2.6 CSV."""
    raw = pd.read_csv(path, skiprows=3, header=None)
    raw = raw.rename(columns={1: "metric"})
    years = raw.iloc[0, 2:].ffill()
    months = raw.iloc[1, 2:]
    income_row = raw[
        raw["metric"]
        .astype(str)
        .str.strip()
        .str.fullmatch(r"Equals:\s*Disposable personal income", case=False, na=False)
    ]
    if income_row.empty:
        return pd.DataFrame(columns=["month", "disposable_income"])
    records = []
    for col, year, month_name in zip(raw.columns[2:], years, months):
        year = pd.to_numeric(year, errors="coerce")
        if pd.isna(year):
            continue
        date = pd.to_datetime(f"{month_name} {int(year)}", format="%b %Y", errors="coerce")
        if pd.notna(date):
            records.append({
                "month": date.to_period("M"),
                "disposable_income": pd.to_numeric(income_row.iloc[0][col], errors="coerce"),
            })
    return pd.DataFrame(records).dropna().sort_values("month").drop_duplicates("month")


def load_cpi_data(path=RAW_DIR / "historical-cpi-u-202603.xlsx"):
    """Load monthly CPI-U values from the BLS historical workbook."""
    raw = pd.read_excel(path, sheet_name="Index values", header=None)
    header_idx = raw.index[raw.iloc[:, 1].astype(str).str.strip().eq("Year")][0]
    values = raw.iloc[header_idx + 2:, 1:14].copy()
    values.columns = ["year", "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    records = []
    for _, row in values.iterrows():
        year = pd.to_numeric(row["year"], errors="coerce")
        if pd.isna(year):
            continue
        for month_num, month_name in enumerate(values.columns[1:], start=1):
            cpi = pd.to_numeric(row[month_name], errors="coerce")
            if pd.notna(cpi):
                records.append({"month": pd.Period(f"{int(year)}-{month_num:02d}", freq="M"), "cpi": cpi})
    return pd.DataFrame(records).sort_values("month").drop_duplicates("month")


def load_macro_data(raw_dir=RAW_DIR):
    retail = load_census_retail_data(Path(raw_dir) / "mrtssales92-present.xlsx")
    income = load_income_data(Path(raw_dir) / "Table.csv")
    cpi = load_cpi_data(Path(raw_dir) / "historical-cpi-u-202603.xlsx")
    macro = retail.merge(income, on="month", how="outer").merge(cpi, on="month", how="outer")
    return macro.sort_values("month").ffill().bfill()


def merge_sales_macro(sales_df, macro_df):
    df = sales_df.copy()
    if "month" not in df:
        df["month"] = pd.to_datetime(df["date"]).dt.to_period("M")
    return df.merge(macro_df, on="month", how="left").sort_values(["item_id", "date"]).reset_index(drop=True)


def load_sample_data(sample_path=PROCESSED_DIR / "m5_sample.csv", max_items=None):
    """Load the pre-processed sample CSV (Streamlit Cloud fallback)."""
    df = pd.read_csv(sample_path, low_memory=False)
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = pd.PeriodIndex(df["month"], freq="M")
    if max_items:
        top_items = df["item_id"].drop_duplicates().head(max_items)
        df = df[df["item_id"].isin(top_items)]
    return df.sort_values(["item_id", "date"]).reset_index(drop=True)


def build_dataset(save_path=None, **sales_kwargs):
    """Build merged sales + macro dataset; falls back to sample CSV on Streamlit Cloud."""
    sales_path = PROCESSED_DIR / "sales_train_validation.csv"
    sample_path = PROCESSED_DIR / "m5_sample.csv"

    calendar_path = PROCESSED_DIR / "calendar.csv"
    if not (sales_path.exists() and calendar_path.exists()) and sample_path.exists():
        max_items = sales_kwargs.get("max_items", None)
        df = load_sample_data(sample_path=sample_path, max_items=max_items)
        try:
            macro = load_macro_data()
            for col in ["retail_sales_total", "disposable_income", "cpi"]:
                if col in df.columns:
                    df = df.drop(columns=[col])
            df = merge_sales_macro(df, macro)
        except Exception:
            pass
        numeric_macro = ["retail_sales_total", "disposable_income", "cpi"]
        existing = [c for c in numeric_macro if c in df.columns]
        if existing:
            df[existing] = df[existing].ffill().bfill()
        return df

    sales = load_sales_data(**sales_kwargs)
    macro = load_macro_data()
    df = merge_sales_macro(sales, macro)
    numeric_macro = ["retail_sales_total", "disposable_income", "cpi"]
    df[numeric_macro] = df[numeric_macro].ffill().bfill()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        out = df.copy()
        out["month"] = out["month"].astype(str)
        out.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":
    build_dataset(save_path=PROCESSED_DIR / "m5_subset.csv")
