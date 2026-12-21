import pandas as pd
import pytest

from src.query_engine import QueryValidationError, build_chart, execute_query, validate_query


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "region": ["N", "N", "S", "S", "E", None],
            "price": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "score": [1, 2, 3, 4, 5, 6],
            "name": ["apple", "banana", "cherry", "avocado", "blueberry", "fig"],
        }
    )


def test_group_by_mean_sorted(df):
    q = validate_query(
        {
            "group_by": ["region"],
            "aggregations": [{"column": "price", "func": "mean"}],
            "sort": {"column": "mean_price", "ascending": False},
            "chart": {"type": "bar", "x": "region", "y": "mean_price"},
        },
        df,
    )
    out = execute_query(df, q)
    assert list(out.columns) == ["region", "mean_price"]
    assert out["mean_price"].tolist() == [60.0, 50.0, 35.0, 15.0]
    assert build_chart(out, q["chart"]) is not None


def test_top_n_rows(df):
    q = validate_query({"sort": {"column": "score", "ascending": False}, "limit": 2}, df)
    assert execute_query(df, q)["score"].tolist() == [6, 5]


def test_filters(df):
    q = validate_query(
        {
            "filters": [
                {"column": "price", "op": ">=", "value": "20"},  # numeric string coerced
                {"column": "region", "op": "in", "value": ["N", "S"]},
                {"column": "name", "op": "contains", "value": "AN"},
            ]
        },
        df,
    )
    assert execute_query(df, q)["name"].tolist() == ["banana"]
    q = validate_query({"filters": [{"column": "region", "op": "is_null", "value": None}]}, df)
    assert execute_query(df, q)["name"].tolist() == ["fig"]


def test_scalar_aggregation_and_group_count(df):
    q = validate_query({"aggregations": [{"column": "price", "func": "sum"}, {"column": "region", "func": "nunique"}]}, df)
    out = execute_query(df, q)
    assert out.to_dict("records") == [{"sum_price": 210.0, "nunique_region": 3}]
    q = validate_query({"group_by": "region", "sort": {"column": "count", "ascending": False}}, df)
    assert execute_query(df, q)["count"].sum() == 6


def test_sort_alias_is_forgiving(df):
    q = validate_query(
        {"group_by": ["region"], "aggregations": [{"column": "price", "func": "max"}], "sort": {"column": "price", "ascending": True}},
        df,
    )
    assert q["sort"]["column"] == "max_price"


@pytest.mark.parametrize(
    "spec, fragment",
    [
        ({"filters": [{"column": "nope", "op": "==", "value": 1}]}, "unknown column"),
        ({"filters": [{"column": "price", "op": "LIKE", "value": 1}]}, "not allowed"),
        ({"filters": [{"column": "price", "op": ">", "value": "abc"}]}, "numeric"),
        ({"filters": [{"column": "price", "op": "in", "value": 3}]}, "list"),
        ({"aggregations": [{"column": "price", "func": "exec"}]}, "not allowed"),
        ({"aggregations": [{"column": "name", "func": "mean"}]}, "numeric"),
        ({"group_by": ["__import__('os')"]}, "unknown column"),
        ({"sort": {"column": "zzz", "ascending": True}}, "not in the result"),
        ({"limit": -5}, "positive integer"),
        ({"limit": "10; drop"}, "positive integer"),
        ({"chart": {"type": "3d", "x": "price"}}, "not allowed"),
        ({"chart": {"type": "bar", "x": "price", "y": "missing"}}, "not in the result"),
        ({"code": "import os"}, "Unknown keys"),
    ],
)
def test_validator_rejects(df, spec, fragment):
    with pytest.raises(QueryValidationError) as exc:
        validate_query(spec, df)
    assert fragment in str(exc.value)


def test_validator_rejects_non_object(df):
    with pytest.raises(QueryValidationError):
        validate_query(["not", "a", "dict"], df)


def test_limit_capped(df):
    assert validate_query({"limit": 10**9}, df)["limit"] == 1000


def test_empty_query_returns_rows(df):
    assert len(execute_query(df, validate_query({}, df))) == len(df)
