"""Spreadsheet normalisation helpers for the DuckDB agent (pure pandas; unit-testable on their own).

- trim_to_table: drop empty/title rows above the real header and empty columns left of it.
- melt_date_columns: turn a wide "one column per month" pivot into a long table (period, value).
- coerce_numeric: turn text columns that are really numbers into numeric columns.
"""
import re
import pandas as pd

_DATE_COL = re.compile(r"\d{4}_\d{2}_\d{2}(_00_00_00)?")
_TOTAL_COL = re.compile(r"(grand_)?total|sum", re.I)


def trim_to_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Return `raw` starting at the header row. A header row is the first row (within the first 15) that has
    at least 3 filled cells and at least 40% of the widest row seen in those first rows."""
    if raw.empty:
        return raw
    head = raw.head(15)
    counts = head.notna().sum(axis=1)
    widest = int(counts.max()) if len(counts) else 0
    if widest < 3:
        return raw
    for idx, n in counts.items():
        if n >= 3 and n >= 0.4 * widest:
            out = raw.loc[idx:].reset_index(drop=True)
            break
    else:
        out = raw
    out = out.dropna(axis=1, how="all")
    out.columns = range(out.shape[1])
    return out


def melt_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    """If four or more column names are dates (after name cleaning), unpivot them to period/value."""
    date_cols = [c for c in df.columns if _DATE_COL.fullmatch(str(c))]
    if len(date_cols) < 4:
        return df
    ids = [c for c in df.columns if c not in date_cols and not _TOTAL_COL.fullmatch(str(c))]
    long = df.melt(id_vars=ids, value_vars=date_cols, var_name="period", value_name="value")
    long["period"] = pd.to_datetime(long["period"].str.slice(0, 10).str.replace("_", "-"), errors="coerce")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    if ids:
        long = long.dropna(subset=ids, how="all")
    return long.dropna(subset=["value"]).reset_index(drop=True)


def coerce_numeric(df: pd.DataFrame, min_share: float = 0.95) -> pd.DataFrame:
    """Object columns where >= min_share of the non-null values parse as numbers become numeric."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            non_null = df[c].dropna()
            if len(non_null) == 0:
                continue
            num = pd.to_numeric(non_null, errors="coerce")
            if num.notna().mean() >= min_share:
                df[c] = pd.to_numeric(df[c], errors="coerce")
    return df
