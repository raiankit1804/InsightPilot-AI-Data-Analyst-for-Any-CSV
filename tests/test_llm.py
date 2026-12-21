"""Claude calls are mocked: no network, no API key needed."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src import llm


@pytest.fixture
def df():
    return pd.DataFrame({"region": ["N", "S", "N"], "price": [1.0, 2.0, 3.0]})


TYPES = {"region": "categorical", "price": "numeric"}
GOOD = {
    "filters": [],
    "group_by": ["region"],
    "aggregations": [{"column": "price", "func": "mean"}],
    "sort": {"column": "mean_price", "ascending": False},
    "limit": None,
    "chart": {"type": "bar", "x": "region", "y": "mean_price"},
}


def test_nl_to_query_valid_first_try(df):
    ask = MagicMock(return_value=json.dumps(GOOD))
    query, _ = llm.nl_to_query("average price by region", df, TYPES, ask=ask)
    assert query["group_by"] == ["region"]
    assert ask.call_count == 1
    # Prompt contains column metadata but not the numeric data values.
    prompt = ask.call_args.args[1]
    assert "price" in prompt and "3.0" not in prompt


def test_nl_to_query_accepts_code_fences(df):
    ask = MagicMock(return_value=f"Here you go:\n```json\n{json.dumps(GOOD)}\n```")
    query, _ = llm.nl_to_query("q", df, TYPES, ask=ask)
    assert query["aggregations"] == [{"column": "price", "func": "mean"}]


def test_nl_to_query_retries_once_then_succeeds(df):
    bad = {**GOOD, "group_by": ["Region "]}  # wrong column name
    ask = MagicMock(side_effect=["not json at all", json.dumps(GOOD)])
    query, _ = llm.nl_to_query("q", df, TYPES, ask=ask)
    assert ask.call_count == 2
    assert "invalid" in ask.call_args_list[1].args[1]

    ask = MagicMock(side_effect=[json.dumps(bad), json.dumps(GOOD)])
    llm.nl_to_query("q", df, TYPES, ask=ask)
    assert "unknown column" in ask.call_args_list[1].args[1]


def test_nl_to_query_gives_up_after_two_failures(df):
    ask = MagicMock(return_value='{"filters": [{"column": "x", "op": "eval", "value": 1}]}')
    with pytest.raises(llm.LLMError, match="couldn't turn that question"):
        llm.nl_to_query("q", df, TYPES, ask=ask)
    assert ask.call_count == 2


def _fake_response(text, stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
    )


def test_ask_claude_uses_model_and_extracts_text(monkeypatch):
    client = MagicMock()
    client.beta.messages.create.return_value = _fake_response("hello")
    monkeypatch.setattr(llm, "get_client", lambda: client)
    assert llm.ask_claude("sys", "prompt") == "hello"
    kwargs = client.beta.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-sonnet-5-5"
    assert kwargs["system"] == "sys"


def test_ask_claude_refusal(monkeypatch):
    client = MagicMock()
    client.beta.messages.create.return_value = _fake_response("", stop_reason="refusal")
    monkeypatch.setattr(llm, "get_client", lambda: client)
    with pytest.raises(llm.LLMError, match="declined"):
        llm.ask_claude("sys", "prompt")


def test_missing_api_key(monkeypatch):
    monkeypatch.setattr(llm, "get_api_key", lambda: None)
    monkeypatch.setattr(llm, "_client", None)
    assert not llm.is_configured()
    with pytest.raises(llm.LLMError, match="No Anthropic API key"):
        llm.get_client()


def test_summarize_eda_sends_only_stats(monkeypatch):
    seen = {}

    def fake_ask(system, prompt, **kw):
        seen["prompt"] = prompt
        return "### Key patterns\n- ok"

    monkeypatch.setattr(llm, "ask_claude", fake_ask)
    out = llm.summarize_eda({"shape": {"rows": 3, "columns": 2}}, "demo")
    assert out.startswith("### Key patterns")
    assert '"rows": 3' in seen["prompt"]
