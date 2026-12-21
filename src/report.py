"""Build a Markdown or HTML report from the EDA, AI summary and AutoML results."""

from __future__ import annotations

import html
from datetime import datetime

import markdown as md
import pandas as pd

from src.automl import AutoMLResult
from src.eda import EDAResult


def df_to_markdown(df: pd.DataFrame, index: bool = False, max_rows: int = 50) -> str:
    """Render a DataFrame as a GitHub Markdown table (no extra dependency)."""
    if df is None or df.empty:
        return "_(none)_"
    df = df.head(max_rows)
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]

    def fmt(v) -> str:
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def build_markdown(
    dataset_name: str,
    eda: EDAResult | None,
    ai_summary: str | None = None,
    automl: AutoMLResult | None = None,
    model_explanation: str | None = None,
    qa_history: list[dict] | None = None,
) -> str:
    parts = [
        f"# InsightPilot report — {dataset_name}",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M}_",
    ]
    if eda is not None:
        parts += [
            "## 1. Dataset overview",
            f"- Rows: **{eda.n_rows:,}**\n- Columns: **{eda.n_cols}**\n- Duplicate rows: **{eda.duplicates:,}**",
            "### Column types",
            df_to_markdown(pd.DataFrame({"column": list(eda.types), "type": list(eda.types.values())})),
            "### Missing values",
            df_to_markdown(eda.missing[eda.missing["missing"] > 0], index=True)
            if (eda.missing["missing"] > 0).any()
            else "No missing values.",
            "### Summary statistics",
            df_to_markdown(eda.summary, index=True),
            "### Top correlations",
            df_to_markdown(eda.top_corr),
            "### Outliers (IQR method)",
            df_to_markdown(eda.outliers),
        ]
    if ai_summary:
        parts += ["## 2. AI summary", ai_summary]
    if qa_history:
        parts.append("## 3. Questions asked")
        for item in qa_history:
            parts += [f"**Q:** {item['question']}", f"**A:** {item.get('answer', '')}"]
    if automl is not None:
        parts += [
            "## 4. AutoML results",
            f"- Target: **{automl.target}** ({automl.task})\n"
            f"- Rows used: **{automl.n_rows_used:,}**, {automl.n_folds}-fold cross-validation\n"
            f"- Best model: **{automl.best_model_name}**",
            "### Model comparison",
            df_to_markdown(automl.comparison),
            "### Top features (best model)",
            df_to_markdown(automl.feature_importance.head(15)),
        ]
        if automl.warnings:
            parts += ["### Automatic warnings", "\n".join(f"- {w}" for w in automl.warnings)]
    if model_explanation:
        parts += ["## 5. Model explanation", model_explanation]
    parts.append(
        "---\n_Privacy: only summary statistics, column names and small aggregated query results "
        "were sent to Claude — never the full dataset._"
    )
    return "\n\n".join(parts) + "\n"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{title}</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:960px;margin:40px auto;padding:0 20px;color:#1f2933;line-height:1.55}}
h1{{border-bottom:3px solid #4f46e5;padding-bottom:8px}} h2{{margin-top:36px;color:#312e81}}
table{{border-collapse:collapse;margin:12px 0;font-size:14px;display:block;overflow-x:auto}}
th,td{{border:1px solid #d9dee5;padding:6px 10px;text-align:left}} th{{background:#eef2ff}}
tr:nth-child(even) td{{background:#f8fafc}} code{{background:#f1f5f9;padding:1px 4px;border-radius:4px}}
</style></head><body>
{body}
</body></html>"""


def markdown_to_html(markdown_text: str, title: str = "InsightPilot report") -> str:
    body = md.markdown(markdown_text, extensions=["tables", "fenced_code"])
    return HTML_TEMPLATE.format(title=html.escape(title), body=body)
