import numpy as np
import pytest

from pypfopt import plotting
from tests.utilities_for_tests import setup_efficient_frontier


@pytest.mark.parametrize("targets", [[1.0, 0.25, 0.20], [0.25, 1.0, 0.20]])
def test_frontier_plot_skips_unattainable_returns(targets):
    plt = pytest.importorskip("matplotlib.pyplot")
    ef = setup_efficient_frontier()
    fig, ax = plt.subplots()
    try:
        with pytest.warns(UserWarning, match="Could not construct portfolio"):
            plotting.plot_efficient_frontier(
                ef, ef_param_range=targets, ax=ax, show_assets=False
            )
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.25, 0.20], atol=1e-5)
    finally:
        plt.close(fig)
