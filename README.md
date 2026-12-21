# 🧭 InsightPilot — AI Data Analyst for Any CSV

Upload a CSV or Excel file and InsightPilot explores it automatically, answers questions in plain English, trains baseline machine-learning models, and uses Claude to explain the findings the way a data analyst would.

![Python](https://img.shields.io/badge/python-3.11-blue) ![Streamlit](https://img.shields.io/badge/streamlit-app-red) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

## The problem

Most people with a spreadsheet have the same questions: *What's in here? Is the data clean? What drives the number I care about? Can I predict it?* Answering them usually takes a notebook, a dozen pandas snippets and some ML know-how. InsightPilot handles the routine work (profiling, charts, baseline models) and uses an LLM only where it helps: turning questions into queries and turning statistics into plain-language explanations.

## Features

| Area | What it does |
|---|---|
| **Upload** | CSV / XLSX upload, or one-click sample datasets (California housing; synthetic student performance). Preview, row/column counts, detected column types (numeric, categorical, boolean, datetime, text, id). |
| **Explore** | Missing values, duplicates, summary statistics, histograms, bar charts, correlation heatmap, top-5 correlations, IQR outlier counts. **AI Summary** sends only the computed statistics to Claude and returns key patterns, data-quality issues and next steps. |
| **Ask** | Ask a question in plain English, for example *"average price by region"*. Claude returns a **strict JSON query spec**. The app validates it against the real columns and a whitelist of operations, then runs it with pandas. It shows a table, a chart and a one-sentence answer. **Model output is never executed as code** (no `exec`/`eval`). |
| **AutoML** | Pick a target, and the app detects whether the task is classification or regression. Preprocessing uses a `Pipeline` + `ColumnTransformer` (imputation, one-hot encoding, scaling). Three models are compared with 5-fold CV: accuracy/F1/ROC-AUC with a confusion matrix, or R²/MAE/RMSE with a predicted-vs-actual plot. You also get feature importance, automatic warnings (imbalance, leakage, small data), an **Explain results** button, a `.joblib` download, and single-row and batch prediction. |
| **Report** | One-click Markdown or HTML report that combines the EDA, the AI summary, your Q&A, the model comparison and the explanations. |

## Architecture

```mermaid
flowchart LR
    U[User] -->|CSV / XLSX / sample| UP[Upload page]
    UP --> EDA[src/eda.py<br/>types · stats · outliers · charts]
    EDA -->|aggregate stats only| LLM[src/llm.py<br/>Claude API]
    U -->|plain-English question| ASK[Ask page]
    ASK -->|column names + question| LLM
    LLM -->|strict JSON spec| QE[src/query_engine.py<br/>validate → pandas]
    QE -->|small result table| LLM
    QE --> ASK
    U -->|target column| AM[src/automl.py<br/>Pipeline · 5-fold CV · 3 models]
    AM -->|metrics + feature names| LLM
    AM --> DL[(best_model.joblib)]
    EDA & AM & LLM --> REP[src/report.py<br/>Markdown / HTML]
```

```
.
├── app.py                 # Streamlit UI: Upload · Explore · Ask · AutoML · Report
├── src/
│   ├── eda.py             # file loading, type detection, EDA statistics, charts
│   ├── query_engine.py    # JSON query validator + pandas executor (no exec/eval)
│   ├── automl.py          # task detection, preprocessing, CV model comparison
│   ├── llm.py             # Claude client, prompts, JSON retry logic
│   ├── report.py          # Markdown / HTML report builder
│   └── samples.py         # built-in sample datasets
├── data/                  # sample datasets (CSV)
├── tests/                 # pytest suite (Claude calls mocked)
├── requirements.txt
└── .env.example
```

## Setup

Requires **Python 3.11**.

```bash
git clone https://github.com/raiankit1804/InsightPilot-AI-Data-Analyst-for-Any-CSV.git
cd InsightPilot-AI-Data-Analyst-for-Any-CSV
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then put your key in .env
streamlit run app.py
```

Get an API key at [console.anthropic.com](https://console.anthropic.com/). The app reads `ANTHROPIC_API_KEY` from `st.secrets` when deployed and from `.env` / the environment locally. The key is never hard-coded. Without a key, everything except the AI buttons still works.

Run the tests (no API key or network needed, because Claude is mocked):

```bash
pytest
```

Regenerate the sample datasets (optional):

```bash
python -m src.samples
```

## How the Claude API is used

All calls go through [`src/llm.py`](src/llm.py) with the official `anthropic` Python SDK and model **`claude-sonnet-5-5`**. Requests opt into the API's server-side refusal fallback (`fallbacks="default"`).

| Feature | What is sent | What comes back |
|---|---|---|
| AI Summary | Shape, column types, missing counts, summary stats, category frequencies, top correlations, outlier counts | Markdown report: patterns, quality issues, next steps |
| Ask your data | Your question, column names and types, and category labels for low-cardinality columns | JSON query spec: validated, then executed with pandas. If the JSON is invalid, the app retries once with the validation errors, then shows a friendly message. |
| One-line answer | Your question and up to 10 rows of the **aggregated** query result | One sentence |
| Explain results | CV metrics, top feature importances, class balance, confusion matrix, automatic warnings | Plain-language explanation with caveats |

🔒 **Privacy:** only summary statistics, column names, category labels and small aggregated query results are sent to Claude, never the full dataset. Each page has an expander that shows exactly what is sent.

### Why JSON instead of generated code?

Running LLM-written pandas code would mean executing untrusted code on your machine. Instead, Claude fills in a small fixed schema:

```json
{"filters":[{"column":"region","op":"==","value":"North"}],
 "group_by":["region"],
 "aggregations":[{"column":"price","func":"mean"}],
 "sort":{"column":"mean_price","ascending":false},
 "limit":10,
 "chart":{"type":"bar","x":"region","y":"mean_price"}}
```

`validate_query` checks every column against the real DataFrame and every op and func against a whitelist (`==, !=, >, >=, <, <=, in, not_in, contains, startswith, is_null, not_null` / `mean, sum, count, min, max, median, std, nunique`). Only then does `execute_query` run it with ordinary pandas calls.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (public or private).
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, and pick the repo, branch `main` and main file `app.py`.
3. Under **Advanced settings**, choose Python **3.11**. In **Secrets**, paste:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
4. Click **Deploy**. Dependencies are installed from `requirements.txt`.

## Limits and notes

- Files larger than 50 MB trigger a warning. Charts use a random sample of at most 100,000 rows.
- AutoML trains on at most 10,000 sampled rows so that cross-validation stays interactive.
- To use a downloaded `.joblib` model, load it with this repo's `src` package importable: `bundle = joblib.load("model.joblib"); bundle["pipeline"].predict(df)`.

## License

[MIT](LICENSE)

---

**Contact:** Ankit Rai · [raiankit9621@gmail.com](mailto:raiankit9621@gmail.com) · [GitHub](https://github.com/raiankit1804)
