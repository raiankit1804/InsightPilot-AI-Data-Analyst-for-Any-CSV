"""Claude API integration.

Privacy rule enforced here: callers pass summary statistics, column names and
small aggregated results — never the raw dataset.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

import anthropic
import pandas as pd

from src.query_engine import (
    ALLOWED_FUNCS,
    ALLOWED_OPS,
    CHART_TYPES,
    QUERY_SCHEMA_DOC,
    QueryValidationError,
    validate_query,
)

MODEL = "claude-sonnet-5-5"
# Server-side refusal fallback: if the model declines, the API retries on a
# fallback model inside the same call. "default" lets the API pick the model.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(Exception):
    """User-facing error from the Claude layer."""


# --------------------------------------------------------------------------- client


def get_api_key() -> str | None:
    """Read the key from Streamlit secrets (when deployed) or .env / environment (locally)."""
    try:
        import streamlit as st

        key = st.secrets.get("ANTHROPIC_API_KEY")  # raises if no secrets.toml exists
        if key:
            return str(key)
    except Exception:
        pass
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    return os.environ.get("ANTHROPIC_API_KEY") or None


def is_configured() -> bool:
    return get_api_key() is not None


_client: anthropic.Anthropic | None = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        key = get_api_key()
        if not key:
            raise LLMError(
                "No Anthropic API key found. Add ANTHROPIC_API_KEY to a .env file "
                "(local) or to the app's Secrets (Streamlit Community Cloud)."
            )
        _client = anthropic.Anthropic(api_key=key)
    return _client


def ask_claude(system: str, prompt: str, max_tokens: int = 8000, effort: str = "low") -> str:
    """Single Claude call; returns the text of the reply or raises LLMError."""
    client = get_client()
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
    except anthropic.AuthenticationError as e:
        raise LLMError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY.") from e
    except anthropic.PermissionDeniedError as e:
        raise LLMError("This API key does not have access to the requested model.") from e
    except anthropic.RateLimitError as e:
        raise LLMError("Claude is rate limited right now. Please wait a moment and try again.") from e
    except anthropic.BadRequestError as e:
        raise LLMError(f"Claude rejected the request: {e.message}") from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"Claude API error ({e.status_code}). Please try again later.") from e
    except anthropic.APIConnectionError as e:
        raise LLMError("Could not reach the Claude API. Check your internet connection.") from e

    if response.stop_reason == "refusal":
        raise LLMError("Claude declined to answer this request.")
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise LLMError("Claude returned an empty response.")
    return text


# --------------------------------------------------------------------------- EDA summary

ANALYST_SYSTEM = (
    "You are a senior data analyst. You receive only aggregate statistics about a dataset "
    "(never raw rows). Be concrete, cite the numbers you were given, and do not invent facts "
    "that are not in the statistics. Write in concise GitHub-flavored Markdown."
)


def summarize_eda(stats: dict, dataset_name: str = "dataset") -> str:
    prompt = (
        f"Here are computed statistics for '{dataset_name}':\n\n"
        f"```json\n{json.dumps(stats, default=str)}\n```\n\n"
        "Write a short report (about 200-300 words) with three sections:\n"
        "### Key patterns\n### Data-quality issues\n### Suggested next steps\n"
        "Use bullet points."
    )
    return ask_claude(ANALYST_SYSTEM, prompt)


# --------------------------------------------------------------------------- NL -> query

QUERY_SYSTEM = f"""You translate a question about a table into a JSON query.
Reply with ONLY a JSON object, no prose and no code fences, matching exactly this schema:
{QUERY_SCHEMA_DOC}

Rules:
- Use only column names from the provided list, spelled exactly.
- Allowed filter ops: {sorted(ALLOWED_OPS)}. "in"/"not_in" take a list; "is_null"/"not_null" take value null.
- Allowed aggregation funcs: {sorted(ALLOWED_FUNCS)}. mean/sum/median/std need numeric columns.
- An aggregated column is named "<func>_<column>", e.g. "mean_price". Use that name in sort and chart.
- Group-by without aggregations returns a "count" column.
- Chart types: {sorted(CHART_TYPES)}. Choose a sensible chart, or "none" for a single number.
- Use empty lists / null for parts you do not need.
- If the question cannot be answered with this schema, return the closest useful query."""


def _extract_json(text: str) -> Any:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    elif not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def describe_columns(df: pd.DataFrame, types: dict[str, str]) -> list[dict]:
    """Column names, types and (for low-cardinality categoricals) the allowed values.

    Category labels are included so Claude can write exact filters like region == "North".
    No row-level data is sent.
    """
    out = []
    for col in df.columns:
        entry = {"name": col, "type": types.get(col, str(df[col].dtype))}
        if types.get(col) in {"categorical", "boolean"}:
            vals = df[col].dropna().astype(str).unique()
            if len(vals) <= 25:
                entry["values"] = sorted(vals.tolist())
        out.append(entry)
    return out


def nl_to_query(
    question: str,
    df: pd.DataFrame,
    types: dict[str, str],
    ask: Callable[[str, str], str] | None = None,
) -> tuple[dict, str]:
    """Ask Claude for a query spec, validate it, retry once with the errors. Returns (query, raw_json)."""
    ask = ask or (lambda system, prompt: ask_claude(system, prompt, max_tokens=4000))
    prompt = (
        f"Columns:\n{json.dumps(describe_columns(df, types))}\n\n"
        f"Question: {question}"
    )
    last_error = ""
    for attempt in range(2):
        full_prompt = prompt if attempt == 0 else (
            f"{prompt}\n\nYour previous reply was invalid:\n{last_error}\n"
            "Return a corrected JSON object only."
        )
        raw = ask(QUERY_SYSTEM, full_prompt)
        try:
            spec = _extract_json(raw)
            return validate_query(spec, df), raw
        except json.JSONDecodeError as e:
            last_error = f"Reply was not valid JSON ({e.msg}). Reply was: {raw[:500]}"
        except QueryValidationError as e:
            last_error = "Validation errors: " + "; ".join(e.errors)
    raise LLMError(
        "Sorry — I couldn't turn that question into a valid query after two tries. "
        "Try rephrasing it using the column names shown above."
        f"\n\nDetails: {last_error}"
    )


def answer_one_liner(question: str, result: pd.DataFrame) -> str:
    """One-sentence plain-English answer from the (small, aggregated) query result."""
    preview = result.head(10).to_csv(index=False)
    prompt = (
        f"Question: {question}\n\nQuery result ({len(result)} rows, first 10 shown as CSV):\n"
        f"{preview}\n\nAnswer the question in ONE plain-English sentence using the numbers above."
    )
    return ask_claude(
        "You are a data analyst. Answer in exactly one sentence. No preamble.", prompt, max_tokens=2000
    )


# --------------------------------------------------------------------------- AutoML explanation


def explain_models(payload: dict) -> str:
    prompt = (
        "Here are the results of an AutoML run (5-fold cross-validation):\n\n"
        f"```json\n{json.dumps(payload, default=str)}\n```\n\n"
        "Explain for a non-expert, in about 250-350 words of Markdown:\n"
        "### What the metrics mean\n(interpret the numbers of the best model and how it compares)\n"
        "### Most important features\n(what the top features suggest)\n"
        "### Watch out for\n(class imbalance, possible target leakage, small data, overfitting — "
        "only those supported by the numbers)\n"
        "### Next steps"
    )
    return ask_claude(ANALYST_SYSTEM, prompt, effort="medium")
