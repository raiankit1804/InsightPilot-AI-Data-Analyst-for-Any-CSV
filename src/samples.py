"""Built-in sample datasets so the app can be demoed without an upload."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SAMPLE_DATASETS = {
    "California housing (regression)": "california_housing.csv",
    "Student performance (synthetic)": "student_performance.csv",
}


def make_student_performance(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic, reproducible student-performance dataset."""
    rng = np.random.default_rng(seed)
    gender = rng.choice(["female", "male"], size=n)
    region = rng.choice(["North", "South", "East", "West"], size=n, p=[0.3, 0.25, 0.25, 0.2])
    parent_edu = rng.choice(
        ["high school", "some college", "bachelor", "master"], size=n, p=[0.35, 0.3, 0.25, 0.1]
    )
    lunch = rng.choice(["standard", "free/reduced"], size=n, p=[0.65, 0.35])
    prep = rng.choice(["none", "completed"], size=n, p=[0.6, 0.4])
    study_hours = np.clip(rng.normal(12, 5, size=n), 0, 40).round(1)
    attendance = np.clip(rng.normal(88, 8, size=n), 40, 100).round(1)
    sleep = np.clip(rng.normal(7, 1.1, size=n), 3, 11).round(1)

    edu_bonus = pd.Series(parent_edu).map(
        {"high school": 0, "some college": 2, "bachelor": 4, "master": 6}
    ).to_numpy()
    base = (
        35
        + 1.4 * study_hours
        + 0.25 * (attendance - 80)
        + 1.5 * (sleep - 7)
        + edu_bonus
        + np.where(prep == "completed", 6, 0)
        + np.where(lunch == "standard", 3, 0)
        + rng.normal(0, 7, size=n)
    )
    math = np.clip(base + np.where(gender == "male", 2, -1) + rng.normal(0, 4, n), 0, 100).round(0)
    reading = np.clip(base + np.where(gender == "female", 4, 0) + rng.normal(0, 4, n), 0, 100).round(0)
    writing = np.clip(0.6 * reading + 0.4 * base + rng.normal(0, 4, n), 0, 100).round(0)
    avg = (math + reading + writing) / 3
    passed = np.where(avg >= 60, "pass", "fail")

    df = pd.DataFrame(
        {
            "student_id": [f"S{i:05d}" for i in range(1, n + 1)],
            "gender": gender,
            "region": region,
            "parent_education": parent_edu,
            "lunch": lunch,
            "test_prep": prep,
            "study_hours_per_week": study_hours,
            "attendance_pct": attendance,
            "sleep_hours": sleep,
            "math_score": math,
            "reading_score": reading,
            "writing_score": writing,
            "result": passed,
        }
    )
    # Inject a little realistic messiness: missing values and a few duplicates.
    for col, frac in [("sleep_hours", 0.04), ("parent_education", 0.03), ("attendance_pct", 0.02)]:
        idx = rng.choice(n, size=int(n * frac), replace=False)
        df.loc[idx, col] = np.nan
    df = pd.concat([df, df.sample(8, random_state=seed)], ignore_index=True)
    return df


def make_california_housing() -> pd.DataFrame:
    from sklearn.datasets import fetch_california_housing

    data = fetch_california_housing(as_frame=True)
    df = data.frame.copy()
    # Add a categorical region column so the dataset has something to group by.
    lat, lon = df["Latitude"], df["Longitude"]
    df["Region"] = np.select(
        [lat >= 38.5, (lat < 38.5) & (lat >= 36), (lat < 36) & (lon < -119)],
        ["Northern", "Central", "Southern Coast"],
        default="Southern Inland",
    )
    return df


def load_sample(name: str) -> pd.DataFrame:
    """Load a sample dataset from /data, generating it if the file is missing."""
    filename = SAMPLE_DATASETS[name]
    path = DATA_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    df = make_california_housing() if filename.startswith("california") else make_student_performance()
    try:
        DATA_DIR.mkdir(exist_ok=True)
        df.to_csv(path, index=False)
    except OSError:
        pass  # read-only filesystem (e.g. some hosts): just return the frame
    return df


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    make_student_performance().to_csv(DATA_DIR / "student_performance.csv", index=False)
    make_california_housing().to_csv(DATA_DIR / "california_housing.csv", index=False)
    print("Sample datasets written to", DATA_DIR)
