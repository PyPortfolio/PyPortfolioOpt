import numpy as np
import pytest

from pypfopt import EfficientFrontier
from pypfopt.exceptions import OptimizationError
from tests.utilities_for_tests import setup_efficient_frontier


def test_nonconvex_objective_rejects_infeasible_weights():
    # With 20 assets capped at 4% each, full investment is impossible.
    ef = setup_efficient_frontier(weight_bounds=(0, 0.04))
    with pytest.raises(OptimizationError, match="Solver status"):
        ef.nonconvex_objective(lambda w, cov: w @ cov @ w, objective_args=ef.cov_matrix)
    assert ef.weights is None


def test_failed_nonconvex_solve_preserves_previous_weights():
    ef = setup_efficient_frontier()
    ef.nonconvex_objective(lambda w, cov: w @ cov @ w, objective_args=ef.cov_matrix)
    previous = ef.weights.copy()

    with pytest.raises(OptimizationError):
        ef.nonconvex_objective(
            lambda w, mu: -w @ mu,
            objective_args=ef.expected_returns,
            constraints=[{"type": "eq", "fun": lambda w: w[0] - 1.5}],
        )
    np.testing.assert_array_equal(ef.weights, previous)


def test_nonconvex_objective_forwards_solver_options():
    ef = setup_efficient_frontier()
    with pytest.raises(OptimizationError, match="Iteration limit"):
        ef.nonconvex_objective(
            lambda w, cov: w @ cov @ w,
            objective_args=ef.cov_matrix,
            solver_options={"maxiter": 1},
        )
    assert ef.weights is None


def test_nonconvex_objective_allows_more_than_100_slsqp_iterations():
    n = 200
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.02, size=(n + 1, n))
    ef = EfficientFrontier(returns.mean(0) * 252, np.cov(returns.T) * 252)

    def negative_sharpe(w, mu, cov):
        return -(w @ mu - 0.02) / np.sqrt(w @ cov @ w)

    weights = ef.nonconvex_objective(
        negative_sharpe, objective_args=(ef.expected_returns, ef.cov_matrix)
    )
    assert sum(weights.values()) == pytest.approx(1)
