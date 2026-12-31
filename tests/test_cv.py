import numpy as np
import pytest

from mvBayes.cv import _avg_crps_sorted, _crps_sorted_1d, _energy_score, mvCV

from tests.conftest import mockBayesModel


def test_crps_identical_samples_is_zero():
    # If all samples equal the truth, CRPS is exactly 0
    assert _crps_sorted_1d(np.zeros(20), 0.0) == pytest.approx(0.0)


def test_crps_nonnegative_and_penalizes_bias():
    np.random.seed(0)
    samples = np.random.randn(200)
    crps_good = _crps_sorted_1d(samples, 0.0)
    crps_bad = _crps_sorted_1d(samples, 5.0)  # forecast far from truth

    assert crps_good >= 0.0
    assert crps_bad > crps_good


def test_avg_crps_averages_dimensions():
    np.random.seed(1)
    samples = np.random.rand(50, 4)
    y_true = np.random.rand(4)

    avg = _avg_crps_sorted(samples, y_true)
    manual = np.mean(
        [_crps_sorted_1d(samples[:, j], y_true[j]) for j in range(4)]
    )
    assert avg == pytest.approx(manual)


EXPECTED_KEYS = {
    "rmse",
    "rSquared",
    "crps",
    "energyScore",
    "coverageTarget",
    "coverage",
    "intervalWidth",
    "intervalScore",
    "fitTime",
    "predictTime",
    "effectiveArgs",
}


@pytest.mark.parametrize("uqTruncMethod", ["gaussian", "empirical"])
def test_mvCV_runs_and_returns_metrics(uqTruncMethod):
    np.random.seed(2)
    X = np.random.rand(40, 3)
    Y = np.random.rand(40, 8)

    out = mvCV(
        mockBayesModel,
        X,
        Y,
        nTrain=25,
        nTest=10,
        nRep=2,
        seed=1,
        uqTruncMethod=uqTruncMethod,
        nBasis=3,
    )

    assert EXPECTED_KEYS.issubset(out.keys())
    for key in ["rmse", "rSquared", "crps", "energyScore", "coverage", "intervalWidth", "intervalScore"]:
        assert len(out[key]) == 2
    assert np.all(out["rmse"] >= 0)
    assert np.all((out["coverage"] >= 0) & (out["coverage"] <= 1))
    assert out["effectiveArgs"]["nTrain"] == 25
    assert out["effectiveArgs"]["nTest"] == 10


def test_mvCV_default_split():
    np.random.seed(3)
    X = np.random.rand(30, 2)
    Y = np.random.rand(30, 6)

    out = mvCV(mockBayesModel, X, Y, nRep=1, seed=0, nBasis=2)
    # Default: nTest = n // 2, nTrain = n - nTest
    assert out["effectiveArgs"]["nTest"] == 15
    assert out["effectiveArgs"]["nTrain"] == 15


def test_mvCV_invalid_uqTruncMethod():
    np.random.seed(4)
    X = np.random.rand(30, 2)
    Y = np.random.rand(30, 6)

    with pytest.raises(ValueError):
        mvCV(
            mockBayesModel,
            X,
            Y,
            nTrain=20,
            nTest=8,
            uqTruncMethod="bogus",
            nBasis=2,
        )


def test_mvCV_invalid_split_raises():
    X = np.random.rand(20, 2)
    Y = np.random.rand(20, 4)

    with pytest.raises(ValueError):
        mvCV(mockBayesModel, X, Y, nTrain=25, nBasis=2)  # nTrain >= n

    with pytest.raises(ValueError):
        mvCV(mockBayesModel, X, Y, nTest=25, nBasis=2)  # nTest >= n


def test_energy_score_matches_definition():
    np.random.seed(5)
    samples = np.random.randn(30, 3)
    y_true = np.random.randn(3)

    term1 = np.mean(np.linalg.norm(samples - y_true, axis=1))
    dmat = np.linalg.norm(samples[:, None, :] - samples[None, :, :], axis=2)
    term2 = 0.5 * np.mean(dmat)

    assert _energy_score(samples, y_true) == pytest.approx(term1 - term2)
    assert _energy_score(np.zeros((10, 3)), np.zeros(3)) == pytest.approx(0.0)


def test_energy_score_univariate_equals_crps():
    np.random.seed(6)
    samples = np.random.randn(40, 1)
    assert _energy_score(samples, [0.3]) == pytest.approx(
        _crps_sorted_1d(samples[:, 0], 0.3)
    )


def test_mvCV_kFolds():
    np.random.seed(7)
    X = np.random.rand(23, 2)
    Y = np.random.rand(23, 5)

    out = mvCV(mockBayesModel, X, Y, kFolds=4, nBasis=2)
    assert len(out["rmse"]) == 4
    assert out["effectiveArgs"]["nRep"] == 4
    assert sum(out["effectiveArgs"]["nTest"]) == 23
    assert out["effectiveArgs"]["nTrain"] == [23 - k for k in out["effectiveArgs"]["nTest"]]


def test_mvCV_univariate_response():
    np.random.seed(8)
    X = np.random.rand(20, 2)
    Y = np.random.rand(20, 1)

    out = mvCV(mockBayesModel, X, Y, nTrain=12, nTest=8, nBasis=1)
    assert np.all(np.isfinite(out["energyScore"]))


def test_mvCV_invalid_uqTruncMethod_fails_before_fitting():
    calls = []

    def countingModel(X, y, **kwargs):
        calls.append(1)
        return mockBayesModel(X, y)

    X = np.random.rand(20, 2)
    Y = np.random.rand(20, 4)
    with pytest.raises(ValueError):
        mvCV(countingModel, X, Y, uqTruncMethod="bogus", nBasis=2)
    assert calls == []


@pytest.mark.parametrize("nMV", [1, 6])
def test_mvCV_extdepth(nMV):
    np.random.seed(9)
    X = np.random.rand(30, 2)
    Y = np.random.rand(30, nMV)

    out = mvCV(mockBayesModel, X, Y, nRep=2, nBasis=1, intervalType="extdepth")
    assert out["effectiveArgs"]["intervalType"] == "extdepth"
    assert np.all((out["coverage"] >= 0) & (out["coverage"] <= 1))
    assert np.all(out["intervalWidth"] > 0)
    assert np.all(out["intervalScore"] >= out["intervalWidth"])


def test_mvCV_invalid_intervalType():
    X = np.random.rand(20, 2)
    Y = np.random.rand(20, 4)
    with pytest.raises(ValueError, match="intervalType"):
        mvCV(mockBayesModel, X, Y, intervalType="bogus", nBasis=2)


if __name__ == "__main__":
    pytest.main()
