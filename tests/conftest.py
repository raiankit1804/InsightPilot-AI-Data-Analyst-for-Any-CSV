import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sales_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame(
        {
            "order_id": np.arange(1, n + 1),
            "region": rng.choice(["North", "South", "East"], n),
            "price": rng.normal(100, 20, n).round(2),
            "quantity": rng.integers(1, 10, n),
            "returned": rng.choice([True, False], n),
            "date": pd.date_range("2024-01-01", periods=n, freq="D"),
        }
    )
