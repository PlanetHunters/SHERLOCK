import numpy as np
import pytest

from sherlockpipe.system_stability.mr_forecast import MrForecast

# median mass (Earth masses) that the forecast gave with the whole posterior of the hyperparameters
MASSES_WITH_THE_FULL_POSTERIOR = {1.0: 1.02, 2.5: 7.03, 6.0: 30.7}


@pytest.mark.parametrize("radius", MASSES_WITH_THE_FULL_POSTERIOR)
def test_the_mass_of_a_radius_is_the_one_of_the_full_posterior(radius):
    np.random.seed(1)
    mass, mass_up_err, mass_low_err = MrForecast.Rstat2M(radius, 0.05 * radius, sample_size=4000)
    assert mass == pytest.approx(MASSES_WITH_THE_FULL_POSTERIOR[radius], rel=0.1)
    assert mass_up_err > 0 and mass_low_err > 0


def test_the_radius_of_a_mass_follows_the_relation():
    np.random.seed(1)
    radius = MrForecast.Mpost2R(np.full(2000, 1.0))
    assert np.median(radius) == pytest.approx(1.0, rel=0.1)
