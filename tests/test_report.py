import pandas as pd

from src import eda, report


def test_report_markdown_and_html():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": ["x", "y", "x", None], "c": [2.0, 4.1, 6.2, 7.9]})
    res = eda.run_eda(df)
    md_text = report.build_markdown("demo.csv", res, ai_summary="### Key patterns\n- a and c move together")
    assert "# InsightPilot report — demo.csv" in md_text
    assert "## 2. AI summary" in md_text
    assert "| column | type |" in md_text
    html = report.markdown_to_html(md_text)
    assert html.startswith("<!DOCTYPE html>") and "<table>" in html


def test_df_to_markdown_escapes_pipes():
    out = report.df_to_markdown(pd.DataFrame({"x": ["a|b"]}))
    assert "a\\|b" in out
