import numpy as np
import pytest

from decision import dynamics as D
from decision import models as M


def test_ddm_matches_closed_form():
    v, a = 1.5, 0.8
    choice, rt = M.ddm_trials(v, a, 0.0, 1.0, 20000, 10.0, 0)
    p_upper = 1 / (1 + np.exp(-2 * v * a))
    mean_dt = a / v * np.tanh(a * v)
    assert np.mean(choice == 1) == pytest.approx(p_upper, abs=0.01)
    assert np.nanmean(rt) == pytest.approx(mean_dt, rel=0.03)


def test_ddm_start_bias_shifts_choices():
    neutral, _ = M.ddm_trials(0.0, 1.0, 0.0, 1.0, 5000, 5.0, 1)
    biased, _ = M.ddm_trials(0.0, 1.0, 0.4, 1.0, 5000, 5.0, 1)
    assert np.mean(neutral == 1) == pytest.approx(0.5, abs=0.03)
    assert np.mean(biased == 1) == pytest.approx(0.7, abs=0.03)


def test_lca_symmetric_input_is_unbiased_and_stronger_side_wins():
    flat = np.full(1500, 5.0)
    choice, _ = M.lca_trials(flat, flat, 1.0, 1.0, 1.0, 1.0, 4000, 2)
    assert np.mean(choice == 1) == pytest.approx(0.5, abs=0.03)
    choice, _ = M.lca_trials(flat + 3, flat, 1.0, 1.0, 1.0, 1.0, 4000, 2)
    assert np.mean(choice == 1) > 0.7


def test_attractor_without_noise_or_input_stays_at_rest():
    p = D.params(sigma=0.0)
    zero = np.zeros(1000)
    choice, rt, traj = M.attractor_trials(
        zero, zero, p["tau"], p["w_rec"], p["w_inh"], p["i0"], p["theta"], p["beta"],
        p["sigma"], p["tau_noise"], p["threshold"], M.U_REST, 3, 0, 1)
    assert (choice == 0).all()
    assert np.allclose(traj[0, -1], M.U_REST, atol=0.005)


def test_rest_state_matches_u_rest():
    assert D.symmetric_fixed_point(0.0, D.params()) == pytest.approx(M.U_REST, abs=0.005)


def test_difference_mode_destabilises_with_input():
    p = D.params()
    assert D.difference_mode_rate(0.0, p) > 0
    assert D.difference_mode_rate(1.2, p) < 0
    assert len(D.stable_points(0.6, 0.6, p)) == 3
