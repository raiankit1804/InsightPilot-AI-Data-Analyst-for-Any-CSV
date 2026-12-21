"""File loading, column-type detection and automatic exploratory data analysis."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

LARGE_FILE_BYTES = 50 * 1024 * 1024  # warn above 50 MB
CHART_SAMPLE_ROWS = 100_000  # sample to this many rows for charts

NUMERIC, CATEGORICAL, BOOLEAN, DATETIME, TEXT, ID = (
    "numeric",
    "categorical",
    "boolean",
    "datetime",
    "text",
    "id",
)


class DataLoadError(Exception):
    """Raised when an uploaded file cannot be parsed into a usable table."""


# --------------------------------------------------------------------------- loading


def load_file(data: bytes, filename: str) -> pd.DataFrame:
    """Parse CSV or Excel bytes into a DataFrame, raising DataLoadError with a clear message."""
    name = filename.lower()
    if not data:
        raise DataLoadError("The file is empty.")
    try:
        if name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(data))
        elif name.endswith((".csv", ".txt", ".tsv")):
            df = _read_csv(data, sep="\t" if name.endswith(".tsv") else None)
        else:
            raise DataLoadError("Unsupported file type. Please upload a .csv or .xlsx file.")
    except DataLoadError:
        raise
    except ImportError as e:
        raise DataLoadError(f"Missing dependency to read this file: {e}") from e
    except Exception as e:  # pandas raises many different parser errors
        raise DataLoadError(f"Could not parse the file: {e}") from e

    df = clean_column_names(df)
    if df.shape[1] == 0 or df.shape[0] == 0:
        raise DataLoadError("The file has no rows or no columns after parsing.")
    if df.shape[1] == 1 and name.endswith(".csv"):
        # Probably a wrong delimiter that the sniffer could not detect.
        raise DataLoadError(
            "Only one column was detected. Check that the file is comma/semicolon separated."
        )
    return df


def _read_csv(data: bytes, sep: str | None) -> pd.DataFrame:
    last_err: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(
                io.BytesIO(data), sep=sep, engine="python" if sep is None else "c", encoding=encoding
            )
        except UnicodeDecodeError as e:
            last_err = e
    raise DataLoadError(f"Could not decode the file text: {last_err}")


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace, fill blank names and make column names unique strings."""
    seen: dict[str, int] = {}
    cols = []
    for i, c in enumerate(df.columns):
        name = str(c).strip() or f"column_{i}"
        if name.startswith("Unnamed:"):
            name = f"column_{i}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cols.append(name)
    df = df.copy()
    df.columns = cols
    return df


# --------------------------------------------------------------------------- types


def detect_column_types(df: pd.DataFrame) -> dict[str, str]:
    """Classify every column as numeric, categorical, boolean, datetime, text or id."""
    return {col: _detect_type(df[col]) for col in df.columns}


def _detect_type(s: pd.Series) -> str:
    non_null = s.dropna()
    n = len(non_null)
    if pd.api.types.is_bool_dtype(s):
        return BOOLEAN
    if n == 0:
        return CATEGORICAL
    nunique = non_null.nunique()
    if pd.api.types.is_datetime64_any_dtype(s):
        return DATETIME
    if pd.api.types.is_numeric_dtype(s):
        if nunique == 2 and set(non_null.unique()) <= {0, 1}:
            return BOOLEAN
        is_int = pd.api.types.is_integer_dtype(s) or bool((non_null % 1 == 0).all())
        if is_int and nunique == n and n > 50 and _is_monotonic_counter(non_null):
            return ID
        return NUMERIC

    as_str = non_null.astype(str)
    lowered = set(as_str.str.lower().unique())
    if lowered <= {"true", "false", "yes", "no", "y", "n", "t", "f"} and nunique <= 2:
        return BOOLEAN
    if _looks_like_datetime(as_str):
        return DATETIME
    # Numbers stored as text (e.g. "1,234")
    numeric = pd.to_numeric(as_str.str.replace(",", "", regex=False), errors="coerce")
    if numeric.notna().mean() > 0.95:
        return NUMERIC
    unique_ratio = nunique / n
    if unique_ratio > 0.95 and n > 50:
        avg_len = as_str.str.len().mean()
        return TEXT if avg_len > 30 or as_str.str.contains(" ").mean() > 0.5 else ID
    if nunique <= 50 or unique_ratio < 0.5:
        return CATEGORICAL
    return TEXT


def _is_monotonic_counter(s: pd.Series) -> bool:
    return s.is_monotonic_increasing or s.is_monotonic_decreasing


def _looks_like_datetime(as_str: pd.Series) -> bool:
    sample = as_str.head(200)
    # Require date-ish separators so plain words/numbers are not parsed as dates.
    if not sample.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{4}-\d{2}", regex=True).mean() > 0.8:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() > 0.9


def columns_of_type(types: dict[str, str], *kinds: str) -> list[str]:
    return [c for c, t in types.items() if t in kinds]


# --------------------------------------------------------------------------- statistics


def sample_for_charts(df: pd.DataFrame, max_rows: int = CHART_SAMPLE_ROWS) -> pd.DataFrame:
    return df.sample(max_rows, random_state=0) if len(df) > max_rows else df


def missing_values(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.isna().sum()
    out = pd.DataFrame({"missing": counts, "missing_pct": (counts / max(len(df), 1) * 100).round(2)})
    return out.sort_values("missing", ascending=False)


def summary_statistics(df: pd.DataFrame, types: dict[str, str]) -> pd.DataFrame:
    num_cols = columns_of_type(types, NUMERIC)
    if not num_cols:
        return pd.DataFrame()
    num = df[num_cols].apply(pd.to_numeric, errors="coerce")
    stats = num.describe().T
    stats["skew"] = num.skew()
    return stats.round(4)


def categorical_summary(df: pd.DataFrame, types: dict[str, str], top: int = 5) -> dict[str, dict]:
    out = {}
    for col in columns_of_type(types, CATEGORICAL, BOOLEAN):
        vc = df[col].astype("string").value_counts(dropna=True)
        out[col] = {
            "unique": int(vc.size),
            "top_values": {str(k): int(v) for k, v in vc.head(top).items()},
        }
    return out


def correlation_matrix(df: pd.DataFrame, types: dict[str, str]) -> pd.DataFrame:
    num_cols = columns_of_type(types, NUMERIC)
    if len(num_cols) < 2:
        return pd.DataFrame()
    return df[num_cols].apply(pd.to_numeric, errors="coerce").corr()


def top_correlations(corr: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    if corr.empty:
        return pd.DataFrame(columns=["feature_a", "feature_b", "correlation"])
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(mask).stack().reset_index()
    pairs.columns = ["feature_a", "feature_b", "correlation"]
    pairs["abs"] = pairs["correlation"].abs()
    pairs = pairs.sort_values("abs", ascending=False).drop(columns="abs").head(n)
    pairs["correlation"] = pairs["correlation"].round(4)
    return pairs.reset_index(drop=True)


def outliers_iqr(df: pd.DataFrame, types: dict[str, str]) -> pd.DataFrame:
    rows = []
    for col in columns_of_type(types, NUMERIC):
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((s < lo) | (s > hi)).sum())
        rows.append(
            {
                "column": col,
                "lower_bound": round(float(lo), 4),
                "upper_bound": round(float(hi), 4),
                "outliers": count,
                "outlier_pct": round(count / len(s) * 100, 2),
            }
        )
    out = pd.DataFrame(rows, columns=["column", "lower_bound", "upper_bound", "outliers", "outlier_pct"])
    return out.sort_values("outliers", ascending=False).reset_index(drop=True)


@dataclass
class EDAResult:
    n_rows: int
    n_cols: int
    types: dict[str, str]
    missing: pd.DataFrame
    duplicates: int
    summary: pd.DataFrame
    categorical: dict[str, dict]
    corr: pd.DataFrame
    top_corr: pd.DataFrame
    outliers: pd.DataFrame

    def to_llm_payload(self) -> dict:
        """Compact, aggregate-only view of the dataset. Contains no raw rows."""
        missing = self.missing[self.missing["missing"] > 0]
        return {
            "shape": {"rows": self.n_rows, "columns": self.n_cols},
            "column_types": self.types,
            "duplicate_rows": self.duplicates,
            "missing_values": {
                c: {"count": int(r["missing"]), "pct": float(r["missing_pct"])}
                for c, r in missing.iterrows()
            },
            "numeric_summary": _df_to_records(self.summary, index_name="column"),
            "categorical_summary": self.categorical,
            "top_correlations": self.top_corr.to_dict(orient="records"),
            "outliers_iqr": self.outliers[self.outliers["outliers"] > 0][
                ["column", "outliers", "outlier_pct"]
            ].to_dict(orient="records"),
        }


def _df_to_records(df: pd.DataFrame, index_name: str) -> list[dict]:
    if df.empty:
        return []
    out = df.reset_index().rename(columns={"index": index_name})
    out = out.replace({np.nan: None})
    return [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}
        for rec in out.to_dict(orient="records")
    ]


def run_eda(df: pd.DataFrame) -> EDAResult:
    types = detect_column_types(df)
    corr = correlation_matrix(df, types)
    return EDAResult(
        n_rows=len(df),
        n_cols=df.shape[1],
        types=types,
        missing=missing_values(df),
        duplicates=int(df.duplicated().sum()),
        summary=summary_statistics(df, types),
        categorical=categorical_summary(df, types),
        corr=corr,
        top_corr=top_correlations(corr),
        outliers=outliers_iqr(df, types),
    )


# --------------------------------------------------------------------------- charts


def histogram(df: pd.DataFrame, col: str) -> go.Figure:
    fig = px.histogram(df, x=col, nbins=40, title=f"Distribution of {col}")
    fig.update_layout(bargap=0.05, height=320, margin=dict(t=50, b=30, l=30, r=10))
    return fig


def bar_counts(df: pd.DataFrame, col: str, top: int = 20) -> go.Figure:
    vc = df[col].astype("string").fillna("(missing)").value_counts().head(top).reset_index()
    vc.columns = [col, "count"]
    fig = px.bar(vc, x=col, y="count", title=f"Top {min(top, len(vc))} values of {col}")
    fig.update_layout(height=320, margin=dict(t=50, b=30, l=30, r=10))
    return fig


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = px.imshow(
        corr.round(2),
        text_auto=len(corr) <= 12,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Correlation heatmap (Pearson)",
    )
    fig.update_layout(height=520, margin=dict(t=50, b=30, l=30, r=10))
    return fig
