import numpy as np
import pytest

from scflowbox.metrics import centroid_accuracy, population_scores


def test_same_population_different_order():
    x = np.array([[0, 0], [2, 1], [1, 2]])
    for score in population_scores(x, x[::-1]).values():
        assert score == pytest.approx(0, abs=1e-12)


def test_unequal_counts_and_known_shift():
    stats = population_scores([[0.0, 0.0]], [[3.0, 4.0]] * 2)
    assert stats["e_sq"] == pytest.approx(50)
    assert stats["energy_l2"] == pytest.approx(10)
    assert stats["rmse_mean"] == pytest.approx(np.sqrt(12.5))
    assert stats["mmd_squared"] == pytest.approx(2 * (1 - np.exp(-0.5)))


def test_centroid_ties_and_order():
    y = [[0], [2], [4]]
    assert centroid_accuracy(y, y) == 1.0
    assert centroid_accuracy(y, [[2], [2], [2]]) == pytest.approx(1 / 3)
    assert centroid_accuracy([[0], [0]], [[0], [0]]) == 0
    with pytest.raises(ValueError):
        centroid_accuracy([[0]], [[0]])


@pytest.mark.parametrize("bad", [[], [[np.nan]], [[np.inf]], [[0, 1]]])
def test_reject_bad_matrices(bad):
    with pytest.raises(ValueError):
        population_scores([[0]], bad)
