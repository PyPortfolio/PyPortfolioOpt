import pickle

import numpy as np
import pytest

from pypfopt import EfficientFrontier
from pypfopt.exceptions import OptimizationError


def test_infeasible_portfolio_error_preserves_solver_status_on_pickle():
    ef = EfficientFrontier(None, np.eye(3))
    ef.add_constraint(lambda w: w <= 0.25)
    with pytest.raises(OptimizationError, match="infeasible") as exc_info:
        ef.min_volatility()

    error = exc_info.value
    restored = pickle.loads(pickle.dumps(error))
    assert restored.args == error.args


def test_optimization_error_preserves_default_message_on_pickle():
    error = OptimizationError()
    restored = pickle.loads(pickle.dumps(error))
    assert restored.args == error.args
