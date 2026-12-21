"""Baseline AutoML: task detection, preprocessing pipeline, 5-fold CV model comparison."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CLASSIFICATION, REGRESSION = "classification", "regression"
MAX_TRAIN_ROWS = 10_000  # keep CV fast and interactive
MAX_CLASSES = 30
HIGH_CARDINALITY = 50


class AutoMLError(ValueError):
    """Raised when a target/dataset cannot be modelled; message is user-facing."""


# --------------------------------------------------------------------------- task detection


def detect_task_type(y: pd.Series) -> str:
    """Classification for non-numeric / boolean / few-integer-valued targets, else regression."""
    y = y.dropna()
    if y.empty:
        raise AutoMLError("The target column has no values.")
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return CLASSIFICATION
    nunique = y.nunique()
    is_integer = bool((y % 1 == 0).all())
    if is_integer and (nunique <= 2 or (nunique <= 15 and nunique / len(y) < 0.05)):
        return CLASSIFICATION
    return REGRESSION


# --------------------------------------------------------------------------- preprocessing


@dataclass
class FeatureSpec:
    numeric: list[str]
    categorical: list[str]
    dropped: dict[str, str]  # column -> reason

    @property
    def used(self) -> list[str]:
        return self.numeric + self.categorical


def select_features(X: pd.DataFrame) -> FeatureSpec:
    """Split features into numeric / categorical and drop columns that cannot be used directly."""
    numeric, categorical, dropped = [], [], {}
    n = len(X)
    for col in X.columns:
        s = X[col]
        if s.isna().all():
            dropped[col] = "all values missing"
        elif pd.api.types.is_datetime64_any_dtype(s):
            dropped[col] = "datetime column"
        elif pd.api.types.is_bool_dtype(s):
            categorical.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            nunique = s.nunique()
            if nunique <= 1:
                dropped[col] = "constant"
            elif nunique == n and n > 50 and bool((s.dropna() % 1 == 0).all()) and (
                s.is_monotonic_increasing or s.is_monotonic_decreasing
            ):
                dropped[col] = "looks like a row id"
            else:
                numeric.append(col)
        else:
            nunique = s.nunique()
            if nunique <= 1:
                dropped[col] = "constant"
            elif nunique > HIGH_CARDINALITY and nunique / max(n, 1) > 0.5:
                dropped[col] = "high-cardinality text / id"
            else:
                categorical.append(col)
    return FeatureSpec(numeric, categorical, dropped)


def build_preprocessor(spec: FeatureSpec) -> ColumnTransformer:
    """Imputation + scaling for numeric, imputation + one-hot for categorical."""
    numeric_pipe = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical_pipe = Pipeline(
        [
            ("to_str", FunctionTransformer(_to_str, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=HIGH_CARDINALITY)),
        ]
    )
    transformers = []
    if spec.numeric:
        transformers.append(("num", numeric_pipe, spec.numeric))
    if spec.categorical:
        transformers.append(("cat", categorical_pipe, spec.categorical))
    if not transformers:
        raise AutoMLError("No usable feature columns remain after preprocessing.")
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def _to_str(X):
    """Cast categorical inputs to str (keeping NaN) so mixed-type columns encode cleanly."""
    X = pd.DataFrame(X).copy()
    for c in X.columns:
        X[c] = X[c].map(lambda v: v if pd.isna(v) else str(v)).astype(object)
    return X


def get_models(task: str, random_state: int = 42) -> dict:
    if task == CLASSIFICATION:
        return {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Random Forest": RandomForestClassifier(n_estimators=150, random_state=random_state, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        }
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=random_state, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
    }


# --------------------------------------------------------------------------- training


@dataclass
class AutoMLResult:
    task: str
    target: str
    comparison: pd.DataFrame
    best_model_name: str
    best_pipeline: Pipeline
    feature_spec: FeatureSpec
    feature_importance: pd.DataFrame
    n_rows_used: int
    n_folds: int
    warnings: list[str] = field(default_factory=list)
    confusion: pd.DataFrame | None = None
    pred_vs_actual: pd.DataFrame | None = None
    class_balance: dict | None = None

    def to_llm_payload(self) -> dict:
        """Metrics, feature names and warnings only — no raw rows."""
        return {
            "task": self.task,
            "target": self.target,
            "rows_used": self.n_rows_used,
            "cv_folds": self.n_folds,
            "model_comparison": self.comparison.round(4).to_dict(orient="records"),
            "best_model": self.best_model_name,
            "top_features": self.feature_importance.head(10).round(4).to_dict(orient="records"),
            "dropped_columns": self.feature_spec.dropped,
            "class_balance": self.class_balance,
            "confusion_matrix": None if self.confusion is None else self.confusion.to_dict(),
            "automatic_warnings": self.warnings,
        }


def prepare_xy(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    if target not in df.columns:
        raise AutoMLError(f"Target column {target!r} not found.")
    notes = []
    data = df[df[target].notna()]
    if len(data) < len(df):
        notes.append(f"Dropped {len(df) - len(data)} rows with a missing target.")
    if len(data) > MAX_TRAIN_ROWS:
        data = data.sample(MAX_TRAIN_ROWS, random_state=42)
        notes.append(f"Sampled {MAX_TRAIN_ROWS:,} rows for training to keep cross-validation fast.")
    return data.drop(columns=[target]), data[target], notes


def train_and_compare(df: pd.DataFrame, target: str, n_folds: int = 5, random_state: int = 42) -> AutoMLResult:
    X, y, warnings = prepare_xy(df, target)
    task = detect_task_type(y)
    if len(X) < 20:
        raise AutoMLError("At least 20 rows with a target value are needed to train models.")
    if len(X) < 200:
        warnings.append(f"Small dataset ({len(X)} rows): metrics will have high variance.")

    spec = select_features(X)
    X = X[spec.used]
    class_balance = None

    if task == CLASSIFICATION:
        y = y.astype(str)
        counts = y.value_counts()
        if counts.size < 2:
            raise AutoMLError("The target has only one class, so there is nothing to predict.")
        if counts.size > MAX_CLASSES:
            raise AutoMLError(
                f"The target has {counts.size} classes. Pick a target with at most {MAX_CLASSES} classes."
            )
        class_balance = {k: round(v / len(y), 4) for k, v in counts.items()}
        min_count = int(counts.min())
        if min_count < 2:
            rare = counts[counts < 2].index.tolist()
            keep = ~y.isin(rare)
            X, y = X[keep], y[keep]
            warnings.append(f"Removed classes with a single example: {rare}.")
            counts = y.value_counts()
            min_count = int(counts.min())
        n_folds = max(2, min(n_folds, min_count))
        if counts.max() / counts.sum() > 0.8:
            warnings.append(
                f"Class imbalance: the majority class is {counts.max() / counts.sum():.0%} of rows; "
                "accuracy alone can be misleading — look at F1 and ROC-AUC."
            )
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        binary = counts.size == 2
        scoring = {
            "accuracy": "accuracy",
            "f1": "f1_weighted",
            "roc_auc": "roc_auc" if binary else "roc_auc_ovr_weighted",
        }
    else:
        y = pd.to_numeric(y, errors="coerce")
        cv = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        scoring = {
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
        }

    rows, pipelines = [], {}
    for name, model in get_models(task, random_state).items():
        pipe = Pipeline([("preprocess", build_preprocessor(spec)), ("model", model)])
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, error_score=np.nan)
        row = {"model": name}
        for metric in scoring:
            vals = scores[f"test_{metric}"]
            if metric in {"mae", "rmse"}:
                vals = -vals
            row[metric] = float(np.nanmean(vals))
            row[f"{metric}_std"] = float(np.nanstd(vals))
        row["fit_seconds"] = float(np.mean(scores["fit_time"]))
        rows.append(row)
        pipelines[name] = pipe

    comparison = pd.DataFrame(rows)
    key = "f1" if task == CLASSIFICATION else "r2"
    if comparison[key].isna().all():
        raise AutoMLError("All models failed during cross-validation. Check the target and feature columns.")
    best_name = str(comparison.loc[comparison[key].idxmax(), "model"])
    comparison = comparison.sort_values(key, ascending=False).reset_index(drop=True)

    best = pipelines[best_name]
    preds = cross_val_predict(best, X, y, cv=cv)
    best.fit(X, y)

    result = AutoMLResult(
        task=task,
        target=target,
        comparison=comparison,
        best_model_name=best_name,
        best_pipeline=best,
        feature_spec=spec,
        feature_importance=feature_importance(best),
        n_rows_used=len(X),
        n_folds=n_folds,
        warnings=warnings,
        class_balance=class_balance,
    )
    if task == CLASSIFICATION:
        labels = sorted(y.unique())
        cm = confusion_matrix(y, preds, labels=labels)
        result.confusion = pd.DataFrame(cm, index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels])
    else:
        result.pred_vs_actual = pd.DataFrame({"actual": y.to_numpy(), "predicted": preds})

    _leakage_checks(result, X, y)
    return result


def _leakage_checks(result: AutoMLResult, X: pd.DataFrame, y: pd.Series) -> None:
    best = result.comparison.iloc[0]
    if result.task == CLASSIFICATION and best["accuracy"] > 0.995:
        result.warnings.append("Near-perfect accuracy: check for target leakage (a feature that encodes the answer).")
    if result.task == REGRESSION and best["r2"] > 0.995:
        result.warnings.append("Near-perfect R²: check for target leakage (a feature derived from the target).")
    fi = result.feature_importance
    if len(fi) > 1 and fi["importance"].iloc[0] > 0.6 * fi["importance"].sum():
        result.warnings.append(
            f"One feature dominates ({fi['feature'].iloc[0]}); confirm it would be available at prediction time."
        )
    if result.task == REGRESSION:
        for col in result.feature_spec.numeric:
            c = X[col].corr(y)
            if pd.notna(c) and abs(c) > 0.98:
                result.warnings.append(f"Feature {col!r} correlates {c:.3f} with the target — possible leakage.")


def feature_importance(pipe: Pipeline) -> pd.DataFrame:
    model = pipe.named_steps["model"]
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = np.atleast_2d(model.coef_)
        imp = np.abs(coef).mean(axis=0)  # inputs are standardized, so magnitudes are comparable
    else:
        imp = np.zeros(len(names))
    out = pd.DataFrame({"feature": names, "importance": imp})
    total = out["importance"].sum()
    if total > 0:
        out["importance"] = out["importance"] / total
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def model_to_bytes(result: AutoMLResult) -> bytes:
    buf = io.BytesIO()
    joblib.dump(
        {
            "pipeline": result.best_pipeline,
            "task": result.task,
            "target": result.target,
            "features": result.feature_spec.used,
            "model_name": result.best_model_name,
        },
        buf,
    )
    return buf.getvalue()


def predict_rows(result: AutoMLResult, rows: pd.DataFrame) -> pd.DataFrame:
    X = rows.reindex(columns=result.feature_spec.used)
    for col in result.feature_spec.numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    out = rows.copy()
    out[f"predicted_{result.target}"] = result.best_pipeline.predict(X)
    model = result.best_pipeline.named_steps["model"]
    if result.task == CLASSIFICATION and hasattr(model, "predict_proba"):
        out["confidence"] = result.best_pipeline.predict_proba(X).max(axis=1).round(4)
    return out
