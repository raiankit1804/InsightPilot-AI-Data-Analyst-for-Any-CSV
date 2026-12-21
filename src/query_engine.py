"""Validate and execute the JSON query spec that Claude produces.

The model never produces code that we run. It produces a small JSON document
in a fixed schema; this module checks every field against the real column
names and a whitelist of operations, then executes it with plain pandas.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

ALLOWED_OPS = {
    "==", "!=", ">", ">=", "<", "<=",
    "in", "not_in", "contains", "startswith", "is_null", "not_null",
}
ALLOWED_FUNCS = {"mean", "sum", "count", "min", "max", "median", "std", "nunique"}
CHART_TYPES = {"bar", "line", "scatter", "pie", "none"}
NO_VALUE_OPS = {"is_null", "not_null"}
DEFAULT_LIMIT = 100
MAX_LIMIT = 1000
TOP_LEVEL_KEYS = {"filters", "group_by", "aggregations", "sort", "limit", "chart"}

QUERY_SCHEMA_DOC = """{
  "filters": [{"column": "<column>", "op": "<op>", "value": <value>}],
  "group_by": ["<column>", ...],
  "aggregations": [{"column": "<column>", "func": "<func>"}],
  "sort": {"column": "<column or aggregate alias>", "ascending": true|false} | null,
  "limit": <int> | null,
  "chart": {"type": "bar|line|scatter|pie|none", "x": "<column or alias>", "y": "<column or alias>"}
}"""


class QueryValidationError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


def agg_alias(func: str, column: str) -> str:
    """Name of the output column for an aggregation, e.g. mean_price."""
    return f"{func}_{column}"


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def validate_query(spec: Any, df: pd.DataFrame) -> dict:
    """Return a normalized copy of ``spec`` or raise QueryValidationError listing every problem."""
    errors: list[str] = []
    if not isinstance(spec, dict):
        raise QueryValidationError(["Query must be a JSON object."])

    unknown = set(spec) - TOP_LEVEL_KEYS
    if unknown:
        errors.append(f"Unknown keys: {sorted(unknown)}")

    columns = set(map(str, df.columns))
    out: dict = {"filters": [], "group_by": [], "aggregations": [], "sort": None,
                 "limit": None, "chart": {"type": "none", "x": None, "y": None}}

    # ---- filters
    filters = spec.get("filters") or []
    if not isinstance(filters, list):
        errors.append("'filters' must be a list.")
        filters = []
    for i, f in enumerate(filters):
        if not isinstance(f, dict):
            errors.append(f"Filter {i} must be an object.")
            continue
        col, op, value = f.get("column"), f.get("op"), f.get("value")
        if col not in columns:
            errors.append(f"Filter {i}: unknown column {col!r}.")
            continue
        if op not in ALLOWED_OPS:
            errors.append(f"Filter {i}: op {op!r} not allowed. Allowed: {sorted(ALLOWED_OPS)}.")
            continue
        if op in NO_VALUE_OPS:
            value = None
        elif op in {"in", "not_in"}:
            if not isinstance(value, list) or not value:
                errors.append(f"Filter {i}: op {op!r} needs a non-empty list value.")
                continue
            if _is_numeric(df[col]):
                try:
                    value = [float(v) for v in value]
                except (TypeError, ValueError):
                    errors.append(f"Filter {i}: column {col!r} is numeric but a value is not.")
                    continue
        elif op in {"contains", "startswith"}:
            if not isinstance(value, (str, int, float)) or isinstance(value, bool):
                errors.append(f"Filter {i}: op {op!r} needs a text value.")
                continue
            value = str(value)
        else:  # comparison
            if isinstance(value, (list, dict)) or value is None:
                errors.append(f"Filter {i}: op {op!r} needs a single scalar value.")
                continue
            if _is_numeric(df[col]):
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    errors.append(f"Filter {i}: column {col!r} is numeric but value {value!r} is not.")
                    continue
            elif op in {">", ">=", "<", "<="} and not pd.api.types.is_datetime64_any_dtype(df[col]):
                value = str(value)
        out["filters"].append({"column": col, "op": op, "value": value})

    # ---- group_by
    group_by = spec.get("group_by") or []
    if isinstance(group_by, str):
        group_by = [group_by]
    if not isinstance(group_by, list):
        errors.append("'group_by' must be a list of column names.")
        group_by = []
    for g in group_by:
        if g not in columns:
            errors.append(f"group_by: unknown column {g!r}.")
        elif g not in out["group_by"]:
            out["group_by"].append(g)

    # ---- aggregations
    aggs = spec.get("aggregations") or []
    if not isinstance(aggs, list):
        errors.append("'aggregations' must be a list.")
        aggs = []
    for i, a in enumerate(aggs):
        if not isinstance(a, dict):
            errors.append(f"Aggregation {i} must be an object.")
            continue
        col, func = a.get("column"), a.get("func")
        if col not in columns:
            errors.append(f"Aggregation {i}: unknown column {col!r}.")
            continue
        if func not in ALLOWED_FUNCS:
            errors.append(f"Aggregation {i}: func {func!r} not allowed. Allowed: {sorted(ALLOWED_FUNCS)}.")
            continue
        if func not in {"count", "nunique", "min", "max"} and not _is_numeric(df[col]):
            errors.append(f"Aggregation {i}: {func} needs a numeric column, {col!r} is not numeric.")
            continue
        entry = {"column": col, "func": func}
        if entry not in out["aggregations"]:
            out["aggregations"].append(entry)

    # Columns that will exist in the result.
    if out["aggregations"] or out["group_by"]:
        result_cols = set(out["group_by"]) | {agg_alias(a["func"], a["column"]) for a in out["aggregations"]}
        if not out["aggregations"]:
            result_cols.add("count")
    else:
        result_cols = columns

    # ---- sort
    sort = spec.get("sort")
    if sort:
        if not isinstance(sort, dict) or "column" not in sort:
            errors.append("'sort' must be an object with 'column' and 'ascending'.")
        else:
            scol = sort["column"]
            if scol not in result_cols:
                # Be forgiving: "price" when sorting an aggregated mean_price.
                matches = [c for c in result_cols if c.endswith(f"_{scol}")]
                if len(matches) == 1:
                    scol = matches[0]
                else:
                    errors.append(f"sort: column {scol!r} is not in the result columns {sorted(result_cols)}.")
                    scol = None
            if scol:
                asc = sort.get("ascending", True)
                if not isinstance(asc, bool):
                    errors.append("sort.ascending must be true or false.")
                else:
                    out["sort"] = {"column": scol, "ascending": asc}

    # ---- limit
    limit = spec.get("limit")
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, (int, float)) or int(limit) != limit or limit <= 0:
            errors.append("'limit' must be a positive integer.")
        else:
            out["limit"] = min(int(limit), MAX_LIMIT)

    # ---- chart
    chart = spec.get("chart") or {"type": "none"}
    if not isinstance(chart, dict):
        errors.append("'chart' must be an object.")
    else:
        ctype = chart.get("type", "none") or "none"
        if ctype not in CHART_TYPES:
            errors.append(f"chart.type {ctype!r} not allowed. Allowed: {sorted(CHART_TYPES)}.")
        elif ctype != "none":
            x, y = chart.get("x"), chart.get("y")
            for axis, val in (("x", x), ("y", y)):
                if val is not None and val not in result_cols:
                    errors.append(f"chart.{axis}: {val!r} is not in the result columns {sorted(result_cols)}.")
            if x is None:
                errors.append("chart.x is required when chart.type is not 'none'.")
            out["chart"] = {"type": ctype, "x": x, "y": y}

    if errors:
        raise QueryValidationError(errors)
    return out


def _apply_filter(df: pd.DataFrame, f: dict) -> pd.Series:
    s = df[f["column"]]
    op, v = f["op"], f["value"]
    if op == "is_null":
        return s.isna()
    if op == "not_null":
        return s.notna()
    if op == "in":
        return s.isin(v) if _is_numeric(s) else s.astype(str).isin([str(x) for x in v])
    if op == "not_in":
        return ~(s.isin(v) if _is_numeric(s) else s.astype(str).isin([str(x) for x in v]))
    if op == "contains":
        return s.astype(str).str.contains(v, case=False, regex=False, na=False)
    if op == "startswith":
        return s.astype(str).str.lower().str.startswith(v.lower(), na=False)
    if not _is_numeric(s):
        if pd.api.types.is_datetime64_any_dtype(s):
            v = pd.to_datetime(v)
        else:
            s = s.astype(str)
            v = str(v)
    if op == "==":
        return s == v
    if op == "!=":
        return s != v
    if op == ">":
        return s > v
    if op == ">=":
        return s >= v
    if op == "<":
        return s < v
    if op == "<=":
        return s <= v
    raise QueryValidationError([f"Unsupported op {op!r}"])  # unreachable after validation


def execute_query(df: pd.DataFrame, query: dict) -> pd.DataFrame:
    """Execute an already-validated query with pandas. No eval/exec anywhere."""
    result = df
    if query["filters"]:
        mask = pd.Series(True, index=df.index)
        for f in query["filters"]:
            mask &= _apply_filter(df, f).fillna(False).astype(bool)
        result = result[mask]

    group_by, aggs = query["group_by"], query["aggregations"]
    if group_by:
        grouped = result.groupby(group_by, dropna=False)
        if aggs:
            named = {agg_alias(a["func"], a["column"]): (a["column"], a["func"]) for a in aggs}
            result = grouped.agg(**named).reset_index()
        else:
            result = grouped.size().reset_index(name="count")
    elif aggs:
        row = {agg_alias(a["func"], a["column"]): result[a["column"]].agg(a["func"]) for a in aggs}
        result = pd.DataFrame([row])

    if query["sort"]:
        result = result.sort_values(query["sort"]["column"], ascending=query["sort"]["ascending"])
    limit = query["limit"] or (None if (group_by or aggs) else DEFAULT_LIMIT)
    if limit:
        result = result.head(limit)
    num = result.select_dtypes("number").columns
    result = result.copy()
    result[num] = result[num].round(4)
    return result.reset_index(drop=True)


def build_chart(result: pd.DataFrame, chart: dict):
    """Return a Plotly figure for the chart spec, or None."""
    import plotly.express as px

    ctype = chart.get("type", "none")
    x, y = chart.get("x"), chart.get("y")
    if ctype == "none" or result.empty or x not in result.columns:
        return None
    if y is not None and y not in result.columns:
        return None
    if y is None:
        if ctype == "pie":
            return None
        return px.histogram(result, x=x)
    if ctype == "bar":
        return px.bar(result, x=x, y=y)
    if ctype == "line":
        return px.line(result.sort_values(x), x=x, y=y, markers=True)
    if ctype == "scatter":
        return px.scatter(result, x=x, y=y)
    if ctype == "pie":
        return px.pie(result, names=x, values=y)
    return None
