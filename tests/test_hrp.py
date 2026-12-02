import numpy as np
import pandas as pd
import pytest

from pypfopt import CovarianceShrinkage, HRPOpt
from tests.utilities_for_tests import get_data, resource


def test_hrp_errors():
    with pytest.raises(ValueError):
        hrp = HRPOpt()

    df = get_data()
    returns = df.pct_change().dropna(how="all")
    returns_np = returns.to_numpy()
    with pytest.raises(TypeError):
        hrp = HRPOpt(returns_np)

    hrp = HRPOpt(returns)
    with pytest.raises(ValueError):
        hrp.optimize(linkage_method="blah")


def test_hrp_portfolio():
    df = get_data()
    returns = df.pct_change().dropna(how="all")
    hrp = HRPOpt(returns)
    w = hrp.optimize(linkage_method="single")

    # uncomment this line if you want generating a new file
    # pd.Series(w).to_csv(resource("weights_hrp.csv"))

    x = pd.read_csv(resource("weights_hrp.csv"), index_col=0).squeeze("columns")
    pd.testing.assert_series_equal(x, pd.Series(w), check_names=False, rtol=1e-2)

    assert isinstance(w, dict)
    assert set(w.keys()) == set(df.columns)
    np.testing.assert_almost_equal(sum(w.values()), 1)
    assert all([i >= 0 for i in w.values()])


def test_portfolio_performance():
    df = get_data()
    returns = df.pct_change().dropna(how="all")
    hrp = HRPOpt(returns)
    with pytest.raises(ValueError):
        hrp.portfolio_performance()
    hrp.optimize(linkage_method="single")
    np.testing.assert_allclose(
        hrp.portfolio_performance(risk_free_rate=0.02),
        (0.21353402380950973, 0.17844159743748936, 1.084579081272277),
    )


def test_pass_cov_matrix():
    df = get_data()
    S = CovarianceShrinkage(df).ledoit_wolf()
    hrp = HRPOpt(cov_matrix=S)
    hrp.optimize(linkage_method="single")
    perf = hrp.portfolio_performance()
    assert perf[0] is None and perf[2] is None
    np.testing.assert_almost_equal(perf[1], 0.10002783894982334)


def test_cluster_var():
    df = get_data()
    returns = df.pct_change().dropna(how="all")
    cov = returns.cov()
    tickers = ["SHLD", "AMD", "BBY", "RRC", "FB", "WMT", "T", "BABA", "PFE", "UAA"]
    var = HRPOpt._get_cluster_var(cov, tickers)
    np.testing.assert_almost_equal(var, 0.00012842967106653283)


def test_quasi_dag():
    df = get_data()
    returns = df.pct_change().dropna(how="all")
    hrp = HRPOpt(returns)
    hrp.optimize(linkage_method="single")
    clusters = hrp.clusters
    assert HRPOpt._get_quasi_diag(clusters)[:5] == [12, 6, 15, 14, 2]


def test_hrp_weight_bounds():
    df = get_data()
    returns = df.pct_change().dropna(how="all")
    unbounded = pd.Series(HRPOpt(returns).optimize())

    hrp = HRPOpt(returns, weight_bounds=(0.02, 0.1))
    w = pd.Series(hrp.optimize())
    np.testing.assert_almost_equal(w.sum(), 1)
    assert (w >= 0.02 - 1e-9).all()
    assert (w <= 0.1 + 1e-9).all()
    # the bounds change the plain HRP answer
    assert unbounded.max() > 0.1
    assert unbounded.min() < 0.02


def test_hrp_weight_bounds_default_unchanged():
    df = get_data()
    returns = df.pct_change().dropna(how="all")
    w1 = HRPOpt(returns).optimize()
    w2 = HRPOpt(returns, weight_bounds=(0, 1)).optimize()
    for ticker in w1:
        assert w1[ticker] == pytest.approx(w2[ticker])


def test_hrp_weight_bounds_per_asset():
    df = get_data()
    returns = df.pct_change().dropna(how="all")
    bounds = [(0, 0.3)] * len(returns.columns)
    bounds[0] = (0.15, 0.3)  # force a minimum in the first ticker
    hrp = HRPOpt(returns, weight_bounds=bounds)
    w = pd.Series(hrp.optimize())
    np.testing.assert_almost_equal(w.sum(), 1)
    assert w[returns.columns[0]] >= 0.15 - 1e-9
    assert (w <= 0.3 + 1e-9).all()


def test_hrp_weight_bounds_with_cov_matrix():
    df = get_data()
    S = CovarianceShrinkage(df).ledoit_wolf()
    hrp = HRPOpt(cov_matrix=S, weight_bounds=(0, 0.08))
    w = pd.Series(hrp.optimize())
    np.testing.assert_almost_equal(w.sum(), 1)
    assert (w <= 0.08 + 1e-9).all()


def test_hrp_weight_bounds_errors():
    df = get_data()
    returns = df.pct_change().dropna(how="all")
    n = len(returns.columns)
    with pytest.raises(ValueError):
        HRPOpt(returns, weight_bounds=(0.1, 1))  # lower bounds add up to more than 1
    # upper bounds add up to less than 1
    with pytest.raises(ValueError):
        HRPOpt(returns, weight_bounds=(0, 0.5 / n))
    with pytest.raises(ValueError):
        HRPOpt(returns, weight_bounds=(-0.1, 1))  # HRP is long only
    with pytest.raises(TypeError):
        HRPOpt(returns, weight_bounds=(0, 0.5, 1))
