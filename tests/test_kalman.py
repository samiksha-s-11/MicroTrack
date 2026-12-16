import numpy as np
import pytest

from src.kalman_filter import KalmanFilter


def test_initialization_and_variable_dt():
    k = KalmanFilter((0, 5, 20, 45))
    np.testing.assert_allclose(k.x, [10, 25, 0, 0, 20, 40])
    k.x[2:4] = (50, -10)
    k.predict(.2)
    k.predict(.05)
    np.testing.assert_allclose(k.xyxy, [12.5, 2.5, 32.5, 42.5])
    with pytest.raises(ValueError):
        k.predict(0)


def test_equal_prior_and_sensor_variance_give_midpoint():
    k = KalmanFilter((0, 0, 20, 40))
    k.update((8, 2, 32, 46))
    np.testing.assert_allclose(k.xyxy, [4, 1, 26, 43])
    assert k.P[0, 0] == pytest.approx(4.5)


def test_velocity_convergence_and_covariance():
    k = KalmanFilter((0, 0, 10, 20))
    for i in range(1, 31):
        k.predict(.1)
        k.update((7*i, 0, 7*i+10, 20))
        np.testing.assert_allclose(k.P, k.P.T, atol=1e-10)
        assert np.linalg.eigvalsh(k.P).min() > 0
    assert k.x[2] == pytest.approx(70, abs=.1)
