"""InsightPilot — AI Data Analyst for Any CSV (Streamlit entry point)."""

from __future__ import annotations

import hashlib

import pandas as pd
import plotly.express as px
import streamlit as st

from src import automl as aml
from src import eda, llm, report
from src.query_engine import build_chart, execute_query
from src.samples import SAMPLE_DATASETS, load_sample

st.set_page_config(page_title="InsightPilot", page_icon="🧭", layout="wide")

PRIVACY_NOTE = (
    "🔒 **Privacy:** only summary statistics, column names (with category labels) and small "
    "aggregated query results are sent to Claude — never the full dataset."
)
PAGES = ["Upload", "Explore", "Ask", "AutoML", "Report"]
DERIVED_KEYS = ["ai_summary", "qa_history", "automl", "explanation", "last_query"]


# --------------------------------------------------------------------------- cached helpers


@st.cache_data(show_spinner="Reading file…")
def load_uploaded(data: bytes, name: str) -> pd.DataFrame:
    return eda.load_file(data, name)


@st.cache_data(show_spinner="Loading sample dataset…")
def load_sample_cached(name: str) -> pd.DataFrame:
    return load_sample(name)


@st.cache_data(show_spinner="Running automatic EDA…")
def compute_eda(dataset_key: str, _df: pd.DataFrame) -> eda.EDAResult:
    return eda.run_eda(_df)


@st.cache_resource(show_spinner=False)
def train_cached(dataset_key: str, target: str, _df: pd.DataFrame) -> aml.AutoMLResult:
    return aml.train_and_compare(_df, target)


@st.cache_data(show_spinner=False)
def chart_sample(dataset_key: str, _df: pd.DataFrame) -> pd.DataFrame:
    return eda.sample_for_charts(_df)


# --------------------------------------------------------------------------- state


def set_dataset(df: pd.DataFrame, name: str, key: str) -> None:
    st.session_state.df = df
    st.session_state.dataset_name = name
    st.session_state.dataset_key = key
    for k in DERIVED_KEYS:
        st.session_state.pop(k, None)
    st.session_state.qa_history = []


def require_data() -> pd.DataFrame | None:
    df = st.session_state.get("df")
    if df is None:
        st.info("Load a dataset on the **Upload** page first.")
    return df


def require_llm() -> bool:
    if not llm.is_configured():
        st.warning(
            "No Anthropic API key configured, so AI features are disabled. Add `ANTHROPIC_API_KEY` "
            "to a `.env` file (local) or to the app's **Secrets** (Streamlit Cloud). "
            "Everything else still works."
        )
        return False
    return True


def current_eda() -> eda.EDAResult:
    return compute_eda(st.session_state.dataset_key, st.session_state.df)


# --------------------------------------------------------------------------- pages


def page_upload() -> None:
    st.header("📤 Upload data")
    st.caption("CSV or Excel (.xlsx). Files above 50 MB are accepted but charts are sampled to 100k rows.")

    up = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls", "tsv"])
    if up is not None:
        data = up.getvalue()
        if len(data) > eda.LARGE_FILE_BYTES:
            st.warning(
                f"Large file ({len(data) / 1e6:.0f} MB). Processing may be slow; charts will use a "
                f"{eda.CHART_SAMPLE_ROWS:,}-row sample."
            )
        key = hashlib.md5(data).hexdigest()
        if st.session_state.get("dataset_key") != key:
            try:
                df = load_uploaded(data, up.name)
            except eda.DataLoadError as e:
                st.error(f"❌ {e}")
                return
            set_dataset(df, up.name, key)
            st.success(f"Loaded **{up.name}**")

    st.markdown("**…or try a built-in sample:**")
    cols = st.columns(len(SAMPLE_DATASETS))
    for col, name in zip(cols, SAMPLE_DATASETS):
        if col.button(f"Load sample: {name}", width="stretch"):
            try:
                df = load_sample_cached(name)
            except Exception as e:  # e.g. no internet to fetch California housing
                st.error(f"Could not load the sample dataset: {e}")
                return
            set_dataset(df, name, f"sample::{name}")
            st.success(f"Loaded sample **{name}**")

    df = st.session_state.get("df")
    if df is None:
        return
    result = current_eda()
    st.subheader(st.session_state.dataset_name)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{result.n_rows:,}")
    c2.metric("Columns", result.n_cols)
    c3.metric("Missing cells", f"{int(result.missing['missing'].sum()):,}")
    c4.metric("Duplicate rows", f"{result.duplicates:,}")
    st.dataframe(df.head(100), width="stretch")
    st.markdown("**Detected column types**")
    types_df = pd.DataFrame(
        {
            "column": list(result.types),
            "detected type": list(result.types.values()),
            "pandas dtype": [str(df[c].dtype) for c in result.types],
            "unique values": [int(df[c].nunique()) for c in result.types],
        }
    )
    st.dataframe(types_df, width="stretch", hide_index=True)


def page_explore() -> None:
    st.header("🔎 Explore (automatic EDA)")
    df = require_data()
    if df is None:
        return
    result = current_eda()
    sample = chart_sample(st.session_state.dataset_key, df)
    if len(sample) < len(df):
        st.caption(f"Charts use a random sample of {len(sample):,} of {len(df):,} rows.")

    tab_q, tab_dist, tab_corr, tab_out, tab_ai = st.tabs(
        ["Data quality", "Distributions", "Correlations", "Outliers", "🤖 AI summary"]
    )
    with tab_q:
        c1, c2 = st.columns(2)
        c1.metric("Duplicate rows", f"{result.duplicates:,}")
        c2.metric("Columns with missing values", int((result.missing["missing"] > 0).sum()))
        st.markdown("**Missing values per column**")
        st.dataframe(result.missing, width="stretch")
        st.markdown("**Summary statistics (numeric columns)**")
        if result.summary.empty:
            st.info("No numeric columns.")
        else:
            st.dataframe(result.summary, width="stretch")
        if result.categorical:
            st.markdown("**Categorical columns**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"column": c, "unique": v["unique"], "top values": ", ".join(v["top_values"])}
                        for c, v in result.categorical.items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    with tab_dist:
        num_cols = eda.columns_of_type(result.types, eda.NUMERIC)
        cat_cols = eda.columns_of_type(result.types, eda.CATEGORICAL, eda.BOOLEAN)
        chosen_num = st.multiselect("Numeric columns (histograms)", num_cols, default=num_cols[:6])
        grid = st.columns(2)
        for i, col in enumerate(chosen_num):
            grid[i % 2].plotly_chart(eda.histogram(sample, col), width="stretch")
        chosen_cat = st.multiselect("Categorical columns (bar charts)", cat_cols, default=cat_cols[:6])
        grid = st.columns(2)
        for i, col in enumerate(chosen_cat):
            grid[i % 2].plotly_chart(eda.bar_counts(sample, col), width="stretch")

    with tab_corr:
        if result.corr.empty:
            st.info("Need at least two numeric columns for correlations.")
        else:
            st.plotly_chart(eda.correlation_heatmap(result.corr), width="stretch")
            st.markdown("**Top 5 strongest correlations**")
            st.dataframe(result.top_corr, width="stretch", hide_index=True)

    with tab_out:
        st.caption("Outliers are values below Q1 − 1.5·IQR or above Q3 + 1.5·IQR.")
        st.dataframe(result.outliers, width="stretch", hide_index=True)
        if not result.outliers.empty:
            col = st.selectbox("Box plot for", result.outliers["column"])
            st.plotly_chart(px.box(sample, y=col, points="outliers"), width="stretch")

    with tab_ai:
        st.info(PRIVACY_NOTE)
        if require_llm() and st.button("✨ Generate AI summary", type="primary"):
            with st.spinner("Claude is reading the statistics…"):
                try:
                    st.session_state.ai_summary = llm.summarize_eda(
                        result.to_llm_payload(), st.session_state.dataset_name
                    )
                except llm.LLMError as e:
                    st.error(str(e))
        if st.session_state.get("ai_summary"):
            st.markdown(st.session_state.ai_summary)
        with st.expander("Exactly what is sent to Claude"):
            st.json(result.to_llm_payload())


def page_ask() -> None:
    st.header("💬 Ask your data")
    df = require_data()
    if df is None:
        return
    result = current_eda()
    st.info(PRIVACY_NOTE)
    st.caption("Columns: " + ", ".join(f"`{c}`" for c in df.columns))
    if not require_llm():
        return

    examples = {
        "Student performance (synthetic)": "average math_score by region, sorted descending",
        "California housing (regression)": "average MedHouseVal by Region",
    }
    with st.form("ask"):
        question = st.text_input(
            "Ask a question in plain English",
            placeholder=examples.get(st.session_state.dataset_name, "top 10 rows by price"),
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted and question.strip():
        with st.spinner("Translating your question into a safe query…"):
            try:
                query, raw = llm.nl_to_query(question, df, result.types)
                table = execute_query(df, query)
            except llm.LLMError as e:
                st.error(str(e))
                return
            except Exception as e:  # pandas edge cases on valid-but-odd queries
                st.error(f"The query was valid but could not be executed: {e}")
                return
        answer = ""
        with st.spinner("Writing a one-line answer…"):
            try:
                answer = llm.answer_one_liner(question, table)
            except llm.LLMError as e:
                answer = f"(No AI answer: {e})"
        st.session_state.last_query = {"question": question, "query": query, "table": table, "answer": answer}
        st.session_state.qa_history.append({"question": question, "answer": answer})

    last = st.session_state.get("last_query")
    if last:
        st.markdown(f"### {last['answer']}")
        fig = build_chart(last["table"], last["query"]["chart"])
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
        st.dataframe(last["table"], width="stretch", hide_index=True)
        with st.expander("Validated query JSON (executed with pandas — no code is run)"):
            st.json(last["query"])


def page_automl() -> None:
    st.header("🤖 AutoML lab")
    df = require_data()
    if df is None:
        return
    result_eda = current_eda()
    candidates = [c for c, t in result_eda.types.items() if t not in {eda.ID, eda.TEXT, eda.DATETIME}]
    default = len(candidates) - 1 if candidates else 0
    target = st.selectbox("Target column (what to predict)", candidates, index=default)
    if not target:
        return
    try:
        task = aml.detect_task_type(df[target])
    except aml.AutoMLError as e:
        st.error(str(e))
        return
    st.markdown(f"Detected task: **{task}**")
    st.caption(
        "Pipeline: median/most-frequent imputation → scaling + one-hot encoding → 3 models, "
        "5-fold cross-validation."
    )

    if st.button("🚀 Train & compare models", type="primary"):
        with st.spinner("Training 3 models with cross-validation…"):
            try:
                st.session_state.automl = train_cached(st.session_state.dataset_key, target, df)
                st.session_state.pop("explanation", None)
            except aml.AutoMLError as e:
                st.error(str(e))
                return

    res: aml.AutoMLResult | None = st.session_state.get("automl")
    if res is None or res.target != target:
        return

    for w in res.warnings:
        st.warning(w)
    st.subheader(f"Model comparison — best: {res.best_model_name}")
    metrics = ["accuracy", "f1", "roc_auc"] if res.task == aml.CLASSIFICATION else ["r2", "mae", "rmse"]
    st.dataframe(
        res.comparison.style.format(precision=4).highlight_max(
            subset=[m for m in metrics if m in {"accuracy", "f1", "roc_auc", "r2"}], color="#d1fae5"
        ),
        width="stretch",
        hide_index=True,
    )
    if res.feature_spec.dropped:
        st.caption("Dropped columns: " + ", ".join(f"{c} ({r})" for c, r in res.feature_spec.dropped.items()))

    c1, c2 = st.columns(2)
    with c1:
        fi = res.feature_importance.head(15).iloc[::-1]
        fig = px.bar(fi, x="importance", y="feature", orientation="h", title="Feature importance (best model)")
        st.plotly_chart(fig, width="stretch")
    with c2:
        if res.task == aml.CLASSIFICATION and res.confusion is not None:
            fig = px.imshow(res.confusion, text_auto=True, color_continuous_scale="Blues",
                            title="Confusion matrix (cross-validated)")
            st.plotly_chart(fig, width="stretch")
        elif res.pred_vs_actual is not None:
            pva = res.pred_vs_actual
            fig = px.scatter(pva, x="actual", y="predicted", opacity=0.4,
                             title="Predicted vs actual (cross-validated)")
            lo, hi = float(pva.min().min()), float(pva.max().max())
            fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="gray"))
            st.plotly_chart(fig, width="stretch")

    st.subheader("🧠 Explain results")
    st.info(PRIVACY_NOTE)
    if require_llm() and st.button("Explain these results in plain language"):
        with st.spinner("Claude is reviewing the metrics…"):
            try:
                st.session_state.explanation = llm.explain_models(res.to_llm_payload())
            except llm.LLMError as e:
                st.error(str(e))
    if st.session_state.get("explanation"):
        st.markdown(st.session_state.explanation)

    st.subheader("📦 Download & predict")
    st.download_button(
        "Download best model (.joblib)",
        data=aml.model_to_bytes(res),
        file_name=f"insightpilot_{res.target}_{res.best_model_name.replace(' ', '_').lower()}.joblib",
        mime="application/octet-stream",
    )
    st.caption("Load with `joblib.load(path)['pipeline'].predict(df)` (needs this repo's `src` package on the path).")

    with st.form("predict"):
        st.markdown("**Predict on a new row**")
        values = {}
        cols = st.columns(3)
        for i, feat in enumerate(res.feature_spec.used):
            series = df[feat]
            box = cols[i % 3]
            if feat in res.feature_spec.numeric:
                values[feat] = box.number_input(feat, value=float(pd.to_numeric(series, errors="coerce").median()))
            else:
                options = series.dropna().astype(str).value_counts().index.tolist()[:50]
                values[feat] = box.selectbox(feat, options) if options else box.text_input(feat)
        if st.form_submit_button("Predict"):
            pred = aml.predict_rows(res, pd.DataFrame([values]))
            out_col = f"predicted_{res.target}"
            msg = f"Predicted **{res.target}**: **{pred[out_col].iloc[0]}**"
            if "confidence" in pred:
                msg += f" (confidence {pred['confidence'].iloc[0]:.0%})"
            st.success(msg)

    batch = st.file_uploader("…or upload a CSV of new rows for batch prediction", type=["csv"], key="batch")
    if batch is not None:
        try:
            new_rows = eda.load_file(batch.getvalue(), batch.name)
            missing = [c for c in res.feature_spec.used if c not in new_rows.columns]
            if missing:
                st.warning(f"Missing columns will be imputed: {missing}")
            preds = aml.predict_rows(res, new_rows)
            st.dataframe(preds.head(200), width="stretch")
            st.download_button("Download predictions CSV", preds.to_csv(index=False), "predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not predict on that file: {e}")


def page_report() -> None:
    st.header("📝 Report")
    df = require_data()
    if df is None:
        return
    md_text = report.build_markdown(
        st.session_state.dataset_name,
        current_eda(),
        ai_summary=st.session_state.get("ai_summary"),
        automl=st.session_state.get("automl"),
        model_explanation=st.session_state.get("explanation"),
        qa_history=st.session_state.get("qa_history"),
    )
    base = st.session_state.dataset_name.rsplit(".", 1)[0].replace(" ", "_")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download Markdown", md_text, f"{base}_report.md", "text/markdown", width="stretch")
    c2.download_button(
        "⬇️ Download HTML",
        report.markdown_to_html(md_text, f"InsightPilot report — {st.session_state.dataset_name}"),
        f"{base}_report.html",
        "text/html",
        width="stretch",
    )
    missing = [
        label
        for key, label in [("ai_summary", "AI summary (Explore)"), ("automl", "AutoML run"), ("explanation", "model explanation (AutoML)")]
        if not st.session_state.get(key)
    ]
    if missing:
        st.caption("Not yet included: " + ", ".join(missing))
    with st.expander("Preview", expanded=True):
        st.markdown(md_text)


# --------------------------------------------------------------------------- main


def main() -> None:
    st.sidebar.title("🧭 InsightPilot")
    st.sidebar.caption("AI data analyst for any CSV")
    page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
    st.sidebar.divider()
    if st.session_state.get("df") is not None:
        st.sidebar.markdown(f"**Dataset:** {st.session_state.dataset_name}")
        st.sidebar.caption(f"{len(st.session_state.df):,} rows × {st.session_state.df.shape[1]} columns")
    st.sidebar.markdown("🟢 Claude connected" if llm.is_configured() else "⚪ Claude not configured")
    st.sidebar.caption(f"Model: `{llm.MODEL}`")
    st.sidebar.divider()
    st.sidebar.caption(PRIVACY_NOTE)

    {"Upload": page_upload, "Explore": page_explore, "Ask": page_ask,
     "AutoML": page_automl, "Report": page_report}[page]()


main()
