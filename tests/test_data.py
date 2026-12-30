import numpy as np
import pytest

from lie_detector import Trajectories, datasets
from lie_detector.null_space import closest, echelon, formula


def test_solutions_of_different_lengths_in_any_order():
    x = np.concatenate([np.linspace(0, 1, 30), np.linspace(0, 1, 20)])
    curve = np.array(["b"] * 30 + ["a"] * 20)
    u = np.where(curve == "a", np.exp(x), 2 * np.exp(x))
    shuffled = np.random.default_rng(0).permutation(50)
    data = Trajectories.from_arrays(curve[shuffled], x[shuffled], u[shuffled])
    assert [len(part) for part in data.split(data.x)] == [20, 30]
    np.testing.assert_allclose(data.derivative(), data.u, rtol=1e-6)


def test_csv_round_trip(tmp_path):
    data = datasets.bernoulli(4, 20)
    data.to_csv(tmp_path / "data.csv")
    copy = Trajectories.from_csv(tmp_path / "data.csv")
    assert copy.names == ("x", "u")
    np.testing.assert_array_equal(copy.x, data.x)
    np.testing.assert_array_equal(copy.u, data.u)
    np.testing.assert_allclose(copy.derivative()[:, 0],
                               2 * copy.u[:, 0] / copy.x - copy.x**2 * copy.u[:, 0]**2, rtol=1e-2)


def test_mistakes_in_the_data_are_reported():
    with pytest.raises(ValueError, match="same value of x"):
        Trajectories.from_arrays([0, 0], [1, 1], [2, 3])
    with pytest.raises(ValueError, match="missing"):
        Trajectories.from_arrays([0, 0], [1, 2], [2, np.nan])
    with pytest.raises(ValueError, match="fewer than the window"):
        Trajectories.from_arrays([0, 0], [1, 2], [2, 3]).derivative()


def test_closest_finds_known_fields_in_a_mixture_and_measures_the_absent_ones():
    fields = np.random.default_rng(0).normal(size=(200, 2, 4))
    known = np.eye(4)[:, :2]
    mixture = known @ np.array([[0.6, -0.8], [0.8, 0.6]])
    recovered, angles = closest(mixture, known, fields)
    assert np.allclose(recovered, known) and np.all(angles < 1e-5)
    assert closest(mixture, np.eye(4)[:, 3], fields)[1][0] > 60


def test_echelon_undoes_the_mixture_of_two_solutions():
    known = np.array([[1, 0], [0, 1], [2, 0], [0, -3.0]])
    readable = echelon(known @ np.array([[0.6, -0.8], [0.8, 0.6]]))
    for column in known.T:
        assert np.linalg.matrix_rank(np.column_stack([readable, column]), tol=1e-10) == 2
    assert (np.abs(readable) < 1e-12).sum() == 4
    assert formula(np.array([1, 1e-5, -2]), ["x", "y", "u"]) == "x - 2 u"
    assert formula(np.array([3, -1.0]), ["1", "1 d/dt"]) == "3 - d/dt"
