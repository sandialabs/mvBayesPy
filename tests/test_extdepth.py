import numpy as np
import pytest

from mvBayes.extdepth import _extdepthRegion, _extremalDepth


def test_nested_curves_are_ordered_from_the_outside_in():
    x = np.tile(np.arange(-2.0, 3.0)[:, None], (1, 4))
    expected = np.array([2, 4, 5, 4, 2]) / 5
    np.testing.assert_allclose(_extremalDepth(x), expected)
    np.testing.assert_allclose(_extremalDepth(x[:, :1]), expected)


def test_full_depth_distribution_is_compared():
    # Rows 0, 1 and 4 are each most extreme at one point, so only the higher
    # depth levels separate them
    x = np.array([[5, 3, 3], [3, 5, 2], [1, 1, 1], [2, 2, 4], [4, 4, 5]])
    np.testing.assert_allclose(_extremalDepth(x), np.array([4, 3, 1, 5, 2]) / 5)


def test_duplicates_tie_and_row_order_is_ignored():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((50, 8))
    x[1] = x[0]
    d = _extremalDepth(x)
    assert d[0] == d[1]
    perm = rng.permutation(50)
    np.testing.assert_allclose(_extremalDepth(x[perm]), d[perm])
    np.testing.assert_allclose(_extremalDepth(x[[0] * 5]), 1)


def test_missing_values_are_rejected():
    with pytest.raises(ValueError, match="missing values"):
        _extremalDepth(np.array([[1, np.nan], [2, 3]]))


def test_region_drops_the_most_extreme_curves():
    # 21 constant curves at -10, ..., 10; alpha = 0.1 drops the outermost pair
    preds = np.tile(np.arange(-10.0, 11.0)[:, None, None], (1, 2, 3))
    lower, upper = _extdepthRegion(preds, alpha=0.1)
    np.testing.assert_allclose(lower, np.full((2, 3), -9))
    np.testing.assert_allclose(upper, np.full((2, 3), 9))


def test_region_rejects_invalid_alpha():
    with pytest.raises(ValueError, match="alpha"):
        _extdepthRegion(np.zeros((3, 1, 2)), alpha=1)


if __name__ == "__main__":
    pytest.main()
