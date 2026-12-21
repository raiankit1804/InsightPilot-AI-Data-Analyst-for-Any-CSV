import numpy as np
import pandas as pd
import pytest

from src import eda


def test_detect_column_types(sales_df):
    types = eda.detect_column_types(sales_df)
    assert types["price"] == eda.NUMERIC
    assert types["quantity"] == eda.NUMERIC
    assert types["region"] == eda.CATEGORICAL
    assert types["returned"] == eda.BOOLEAN
    assert types["date"] == eda.DATETIME
    assert types["order_id"] == eda.ID


def test_detect_types_from_strings():
    n = 120
    df = pd.DataFrame(
        {
            "when": pd.date_range("2023-01-01", periods=n).strftime("%Y-%m-%d"),
            "flag": ["yes", "no"] * (n // 2),
            "amount": [f"{i},000" for i in range(n)],
            "comment": [f"this is a long free text comment number {i}" for i in range(n)],
            "sku": [f"SKU{i:05d}" for i in range(n)],
            "binary": [0, 1] * (n // 2),
        }
    )
    types = eda.detect_column_types(df)
    assert types == {
        "when": eda.DATETIME,
        "flag": eda.BOOLEAN,
        "amount": eda.NUMERIC,
        "comment": eda.TEXT,
        "sku": eda.ID,
        "binary": eda.BOOLEAN,
    }


def test_all_missing_column_is_categorical():
    assert eda.detect_column_types(pd.DataFrame({"x": [np.nan] * 5}))["x"] == eda.CATEGORICAL


def test_load_csv_and_bad_files():
    df = eda.load_file(b"a;b\n1;2\n3;4\n", "x.csv")  # delimiter sniffed
    assert list(df.columns) == ["a", "b"]
    with pytest.raises(eda.DataLoadError):
        eda.load_file(b"", "x.csv")
    with pytest.raises(eda.DataLoadError):
        eda.load_file(b"hello", "x.pdf")


def test_clean_column_names_deduplicates():
    df = pd.DataFrame([[1, 2, 3]], columns=["a", "a", " "])
    assert list(eda.clean_column_names(df).columns) == ["a", "a_1", "column_2"]


def test_eda_outputs(sales_df):
    df = sales_df.copy()
    df.loc[0:9, "price"] = np.nan
    df.loc[10, "price"] = 10_000  # outlier
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    res = eda.run_eda(df)
    assert res.duplicates == 1
    assert res.missing.loc["price", "missing"] == 11  # 10 + the duplicated row 5
    assert res.outliers.set_index("column").loc["price", "outliers"] >= 1
    assert len(res.top_corr) <= 5
    payload = res.to_llm_payload()
    # The LLM payload must contain aggregates only, never raw rows.
    assert set(payload) == {
        "shape", "column_types", "duplicate_rows", "missing_values",
        "numeric_summary", "categorical_summary", "top_correlations", "outliers_iqr",
    }
    assert "10000" not in str(payload["categorical_summary"])


def test_load_xlsx(tmp_path):
    src = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    path = tmp_path / "t.xlsx"
    src.to_excel(path, index=False)
    df = eda.load_file(path.read_bytes(), "t.xlsx")
    assert df.shape == (2, 2) and list(df.columns) == ["a", "b"]
