import numpy as np

from decision import config as C
from decision import data


def test_valid_rt_mask():
    response = np.array([1, -1, 0, 1, 1, -1, 1])
    rt = np.array([0.30, 0.25, 0.40, 0.05, 1.80, np.inf, 0.30])
    direction = np.array([1, -1, 0, 1, 1, -1, -1])
    assert data.valid_rt_mask(response, rt, direction).tolist() == [
        True, True, False, False, False, False, False]


def test_active_units_uses_prestimulus_baseline():
    spks = np.zeros((2, 10, C.N_BINS), np.int8)
    spks[0, :, : C.STIM_BIN : 10] = 1
    spks[1, :, C.STIM_BIN:] = 1
    assert data.active_units(spks).tolist() == [True, False]


def test_population_response_is_baseline_subtracted_and_ordered():
    rng = np.random.default_rng(0)
    rate = np.full((30, 40, C.N_BINS), 5.0)
    rate[:, 20:, C.STIM_BIN + 5:] = 25.0
    spks = rng.poisson(rate * C.BIN)
    low, high = data.population_response(spks, [np.arange(20), np.arange(20, 40)])
    assert abs(low[: C.STIM_BIN].mean()) < 1e-9
    assert high[C.STIM_BIN + 20:].mean() > low[C.STIM_BIN + 20:].mean() + 1.0
