import numpy as np
import pandas as pd
import pytest

from pypfopt import (
    EfficientCDaR,
    EfficientCVaR,
    EfficientSemivariance,
    expected_returns,
)
from tests.utilities_for_tests import get_data


@pytest.mark.parametrize(
    "optimizer", [EfficientSemivariance, EfficientCVaR, EfficientCDaR]
)
def test_return_columns_follow_expected_returns(optimizer):
    returns = pd.DataFrame(
        {
            "A": [0.02, -0.01, 0.03, -0.02, 0.01, 0.02],
            "B": [-0.03, -0.02, -0.01, -0.04, -0.02, -0.01],
        }
    )
    mu = pd.Series({"A": 0.05, "B": 0.20})
    weights = optimizer(mu, returns).efficient_return(0.10)
    reordered = optimizer(mu.iloc[::-1], returns)
    assert reordered.efficient_return(0.10) == pytest.approx(weights, abs=1e-4)
    pd.testing.assert_frame_equal(reordered.returns, returns[["B", "A"]])
    assert list(returns.columns) == ["A", "B"]


def test_semivariance_uses_stock_histories_in_ticker_order():
    prices = get_data().dropna()
    returns = expected_returns.returns_from_prices(prices)
    mu = expected_returns.mean_historical_return(prices).sort_index()
    es = EfficientSemivariance(mu, returns)
    pd.testing.assert_frame_equal(es.returns, returns.loc[:, mu.index])


@pytest.mark.parametrize(
    "tickers, columns",
    [
        (["A", "B"], ["A", "X"]),
        (["A", "A"], ["A", "B"]),
        (["A", "B"], ["A", "A"]),
        ([True, False], [1, 0]),
        (["2024-02-05", "20240205"], pd.date_range("2024-02-05", periods=2)),
    ],
)
def test_invalid_return_labels(tickers, columns):
    returns = pd.DataFrame([[0.01, -0.02]], columns=columns)
    with pytest.raises(ValueError, match="returns columns do not match"):
        EfficientSemivariance(pd.Series([0.05, 0.20], index=tickers), returns)


def test_unlabeled_returns_use_positional_order():
    values = np.array([[0.01, -0.02], [0.03, -0.01]])
    mu = pd.Series({"B": 0.2, "A": 0.05})
    returns = pd.DataFrame(values, columns=["A", "B"])
    for histories in (values, pd.DataFrame(values)):
        np.testing.assert_array_equal(EfficientCVaR(mu, histories).returns, values)
    for estimates in (mu.to_numpy(), mu.tolist(), pd.Series(mu.to_numpy()), None):
        pd.testing.assert_frame_equal(
            EfficientCVaR(estimates, returns).returns, returns
        )


@pytest.mark.parametrize(
    "tickers", [pd.Index([0, 1]), pd.IntervalIndex.from_tuples([(0, 2), (1, 3)])]
)
def test_explicit_non_string_tickers(tickers):
    returns = pd.DataFrame([[0.01, -0.02]], columns=tickers[::-1])
    mu = pd.Series([0.05, 0.20], index=tickers)
    es = EfficientSemivariance(mu, returns)
    pd.testing.assert_frame_equal(es.returns, returns.iloc[:, ::-1])
