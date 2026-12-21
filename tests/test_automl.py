import io

import joblib
import numpy as np
import pandas as pd
import pytest

from src import automl as aml


def test_detect_task_type():
    assert aml.detect_task_type(pd.Series(["a", "b", "a"])) == aml.CLASSIFICATION
    assert aml.detect_task_type(pd.Series([True, False, True])) == aml.CLASSIFICATION
    assert aml.detect_task_type(pd.Series([0, 1, 1, 0, 1])) == aml.CLASSIFICATION
    assert aml.detect_task_type(pd.Series([1, 2, 3] * 100)) == aml.CLASSIFICATION  # few integer levels
    assert aml.detect_task_type(pd.Series(np.linspace(0, 1, 300))) == aml.REGRESSION
    assert aml.detect_task_type(pd.Series(range(300))) == aml.REGRESSION  # many integer levels
    with pytest.raises(aml.AutoMLError):
        aml.detect_task_type(pd.Series([np.nan, np.nan]))


def _mixed_frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "age": rng.normal(40, 10, n),
            "city": rng.choice(["A", "B", "C"], n),
            "constant": 1,
            "free_text": [f"unique text {i}" for i in range(n)],
            "mixed": rng.choice(["x", 1, 2.5], n).astype(object),
        }
    )
    df.loc[::10, "age"] = np.nan
    df.loc[::7, "city"] = np.nan
    return df


def test_select_features_and_preprocessor():
    df = _mixed_frame()
    spec = aml.select_features(df)
    assert spec.numeric == ["age"]
    assert set(spec.categorical) == {"city", "mixed"}
    assert set(spec.dropped) == {"row_id", "constant", "free_text"}

    pre = aml.build_preprocessor(spec)
    out = pre.fit_transform(df)
    out = out.toarray() if hasattr(out, "toarray") else out
    assert not np.isnan(out).any()  # imputation worked
    names = list(pre.get_feature_names_out())
    assert names[0] == "age"
    assert any(n.startswith("city_") for n in names)  # one-hot encoded
    assert abs(out[:, 0].mean()) < 1e-9  # scaled
    # Unseen category at predict time must not crash.
    new = df.head(1).copy()
    new["city"] = "ZZZ"
    pre.transform(new)


def test_preprocessor_requires_features():
    with pytest.raises(aml.AutoMLError):
        aml.build_preprocessor(aml.FeatureSpec([], [], {}))


def test_train_classification_end_to_end():
    rng = np.random.default_rng(1)
    n = 150
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "noise": rng.normal(size=n), "grp": rng.choice(["a", "b"], n)})
    df["label"] = np.where(x + rng.normal(0, 0.3, n) > 0, "yes", "no")
    res = aml.train_and_compare(df, "label")
    assert res.task == aml.CLASSIFICATION
    assert set(res.comparison["model"]) == {"Logistic Regression", "Random Forest", "Gradient Boosting"}
    assert {"accuracy", "f1", "roc_auc"} <= set(res.comparison.columns)
    assert res.comparison["accuracy"].iloc[0] > 0.7
    assert res.confusion.shape == (2, 2)
    assert res.feature_importance["feature"].iloc[0] == "x"
    assert any("Small dataset" in w for w in res.warnings)

    bundle = joblib.load(io.BytesIO(aml.model_to_bytes(res)))
    assert bundle["target"] == "label"
    preds = aml.predict_rows(res, df.drop(columns="label").head(3))
    assert "predicted_label" in preds and "confidence" in preds


def test_train_regression_end_to_end():
    rng = np.random.default_rng(2)
    n = 220
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.choice(["u", "v"], n)})
    df["y"] = 3 * df["a"] - df["b"] + rng.normal(0, 0.5, n)
    res = aml.train_and_compare(df, "y")
    assert res.task == aml.REGRESSION
    assert {"r2", "mae", "rmse"} <= set(res.comparison.columns)
    assert res.comparison["r2"].iloc[0] > 0.8
    assert res.pred_vs_actual.shape == (n, 2)
    payload = res.to_llm_payload()
    assert payload["best_model"] == res.best_model_name


def test_train_rejects_single_class():
    df = pd.DataFrame({"x": range(50), "y": ["a"] * 50})
    with pytest.raises(aml.AutoMLError):
        aml.train_and_compare(df, "y")
