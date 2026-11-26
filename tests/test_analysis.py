import numpy as np
import pytest

from decision import bridge as B
from decision import decoders as Dc
from decision import dynamics as D
from decision import neural as N


@pytest.mark.parametrize("total_input", [0.0, 0.5, 0.62, 1.0])
def test_reduction_matches_full_network(total_input):
    p = D.params()
    assert B.measured_rate(total_input, p) == pytest.approx(D.difference_mode_rate(total_input, p),
                                                            rel=0.02, abs=0.05)


def test_operating_point_drift_sign_follows_input_difference():
    p = D.params()
    assert B.operating_point(0.8, 0.4, p)["v_eff"] > 0
    assert B.operating_point(0.4, 0.8, p)["v_eff"] < 0


def test_dtw_is_zero_for_identical_and_tolerates_time_shift():
    a = np.c_[np.linspace(0, 1, 30), np.zeros(30)]
    shifted = np.r_[np.zeros((5, 2)), a[:-5]]
    assert N.dtw(a, a) == 0
    assert N.dtw(a, shifted) < np.linalg.norm(a - shifted, axis=1).mean()


def test_divergence_latency_finds_planted_onset():
    rng = np.random.default_rng(0)
    t = np.arange(50) * 0.01 - 0.1
    x = rng.normal(size=(200, 10, 50))
    is_left = np.arange(200) < 100
    x[:100, :, t >= 0.1] += 1.0
    latency, _, _ = N.divergence_latency(x, is_left, t, n_perm=100)
    assert latency == pytest.approx(0.1, abs=0.015)


def test_decoder_onset_needs_above_chance_accuracy():
    centres = np.array([-0.05, 0.0, 0.05, 0.10, 0.15])
    acc = np.array([0.5, 0.52, 0.55, 0.9, 0.92])
    assert Dc.onset(centres, acc, 100) == pytest.approx(0.10)
