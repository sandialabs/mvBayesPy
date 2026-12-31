"""Smoke tests for the elastic-FDA and PNS code paths.

These require the optional ``fdasrsf`` dependency and are skipped automatically
when it is not installed. CI installs it.
"""

import numpy as np
import pytest

import mvBayes

from tests.conftest import DEFAULT_NSAMPLES, mockBayesModel

pytest.importorskip("fdasrsf")


def _bumps(n, nMV, seed=0):
    """Generate smooth, strictly-positive-ish curves suitable for elastic FDA."""
    rng = np.random.default_rng(seed)
    tt = np.linspace(0, 1, nMV)
    Y = np.zeros((n, nMV))
    for i in range(n):
        center = rng.uniform(0.3, 0.7)
        width = rng.uniform(0.05, 0.15)
        amp = rng.uniform(1.0, 2.0)
        Y[i] = amp * np.exp(-((tt - center) ** 2) / (2 * width**2))
    return Y


def test_basisSetup_pns():
    from mvBayes import basisSetup

    Y = _bumps(30, 20, seed=1)
    bs = basisSetup(Y, basisType="pns", nBasis=3)

    assert bs.basisType == "pns"
    assert bs.nBasis == 3
    assert bs.coefs.shape[0] == 30


def test_mvBayesElastic_smoke():
    Y = _bumps(30, 20, seed=2)
    X = np.random.rand(30, 3)

    mod = mvBayes.mvBayesElastic(mockBayesModel, X, Y, nBasis=3)

    pred = mod.predict(X)
    assert pred.shape[0] == DEFAULT_NSAMPLES
    assert pred.shape[1] == X.shape[0]


@pytest.fixture(scope="module")
def aligned():
    """Bumps whose height and location depend on the inputs, and their alignment."""
    import fdasrsf as fs

    X = np.random.default_rng(1).random((30, 2))
    tt = np.linspace(0, 1, 60)
    Y = _bumpsAt(X, tt)
    warpData = fs.fdawarp(Y.T, tt)
    warpData.srsf_align(parallel=False)
    return X, Y, warpData


def _bumpsAt(X, tt):
    return (1 + X[:, [1]]) * np.exp(
        -((tt - 0.35 - 0.3 * X[:, [0]]) ** 2) / (2 * 0.09**2)
    )


def _relErr(Yhat, Y):
    return np.sqrt(np.mean((Yhat - Y) ** 2) / np.mean((Y - Y.mean(axis=0)) ** 2))


@pytest.mark.parametrize("basisType", ["jfpca", "jfpcah"])
def test_elastic_basis(aligned, basisType):
    _, Y, warpData = aligned
    b = mvBayes.basisSetupElastic(Y, warpData, basisType)

    assert b.propVarExplained >= 0.99
    np.testing.assert_allclose(b.basis @ b.basis.T, np.eye(b.nBasis), atol=1e-10)
    np.testing.assert_allclose(
        (b.YjointElastic - b.Ycenter) @ b.basis.T, b.coefs, atol=1e-8
    )
    # Joint vectors map back to the original, unaligned functions
    assert _relErr(b.toFunctions(b.YjointElastic), Y) < 0.03


@pytest.mark.parametrize("basisType", ["jfpca", "jfpcah"])
def test_elastic_weight_near_optimal(aligned, basisType):
    _, Y, warpData = aligned
    b = mvBayes.basisSetupElastic(Y, warpData, basisType, nBasis=4)
    best = _relErr(b.toFunctions(b.getYtrunc()), Y)

    nF = 60 + int(b.basisConstruct.srsf)
    F = b.YjointElastic[:, :nF]
    W = b.YjointElastic[:, nF:] / b.basisConstruct.C
    for C in [0.1, 1, 3, 10, 100, 4000]:
        g = np.hstack((F, C * W))
        U, s, Vt = np.linalg.svd(g - g.mean(axis=0), full_matrices=False)
        g = (U[:, :4] * s[:4]) @ Vt[:4] + g.mean(axis=0)
        assert best <= 1.05 * _relErr(b._toFunctions(g[:, :nF], g[:, nF:] / C), Y)


@pytest.mark.parametrize("shift", [-1000, 1000])
def test_elastic_weight_ignores_vertical_shift(aligned, shift):
    import copy

    _, Y, warpData = aligned
    C = mvBayes.basisSetupElastic(Y, warpData, nBasis=4).basisConstruct.C
    shifted = copy.copy(warpData)
    shifted.f = warpData.f + shift
    shifted.fn = warpData.fn + shift
    b = mvBayes.basisSetupElastic(Y + shift, shifted, nBasis=4)
    np.testing.assert_allclose(b.basisConstruct.C, C, rtol=1e-3)


@pytest.mark.parametrize("basisType", ["jfpca", "jfpcah"])
def test_elastic_projection(aligned, basisType):
    _, Y, warpData = aligned
    b = mvBayes.basisSetupElastic(Y, warpData, basisType)

    coefs = b.getCoefs(Y[:5])
    np.testing.assert_allclose(b.basisConstruct.new_coef, coefs, atol=1e-8)
    # Not a cached projection of the previous functions
    np.testing.assert_allclose(b.toFunctions(b.preprocessY(Y[5:10])), Y[5:10], atol=0.1)


@pytest.mark.parametrize("basisType", ["jfpca", "jfpcah"])
def test_elastic_sobol_is_for_original_functions(aligned, basisType):
    X, Y, warpData = aligned
    mod = mvBayes.mvBayesElastic(mockBayesModel, X, Y, warpData, basisType)
    joint = mod.basisInfo.YjointElastic
    out = mod.transformSaltelliMC(np.stack((joint, joint)))
    assert out.shape == (2, 30, 60)
    assert _relErr(out[1], Y) < 0.03


@pytest.mark.parametrize("basisType", ["jfpca", "jfpcah"])
def test_jointFromWarpData_matches_training_vectors(aligned, basisType):
    _, Y, warpData = aligned
    b = mvBayes.basisSetupElastic(Y, warpData, basisType, nBasis=3)
    np.testing.assert_allclose(b.jointFromWarpData(warpData), b.YjointElastic, atol=1e-6)
    idx = [4, 0, 7]
    np.testing.assert_allclose(
        b.jointFromWarpData(warpData, idx), b.YjointElastic[idx], atol=1e-6
    )


def test_mvBayesElastic_idx(aligned):
    X, Y, warpData = aligned
    idx = np.array([5, 2, 11, 20, 8, 14])
    mod = mvBayes.mvBayesElastic(
        mockBayesModel, X[idx], Y[idx], warpData, nBasis=2, idx=idx
    )
    np.testing.assert_array_equal(mod.basisInfo.warpData.f.T, Y[idx])
    assert mod.basisInfo.coefs.shape == (6, 2)
    assert warpData.fn.shape[1] == 30  # the caller's object is untouched


@pytest.mark.parametrize("intervalType", ["euclidean", "extdepth"])
@pytest.mark.parametrize("basisType", ["jfpca", "jfpcah"])
def test_mvCV_elastic(aligned, basisType, intervalType):
    X, Y, warpData = aligned
    out = mvBayes.mvCV(
        _quadraticModel, X, Y, kFolds=3, warpData=warpData, basisType=basisType,
        intervalType=intervalType, nBasis=4,
    )
    for key in ["rmse", "crps", "energyScore", "coverage", "intervalWidth", "intervalScore"]:
        assert np.all(np.isfinite(out[key])), key
    # Heights and locations are smooth functions of the inputs
    assert np.all(out["rSquared"] > 0.8)


def _quadraticModel(X, y):
    """Least squares on a quadratic surface, with identical posterior samples."""

    def features(X):
        return np.column_stack((np.ones(len(X)), X, X**2, X[:, 0] * X[:, 1]))

    class Model:
        beta = np.linalg.lstsq(features(X), y, rcond=None)[0]

        def predict(self, Xtest):
            return np.tile(features(Xtest) @ self.beta, (50, 1))

    return Model()


def test_mvCV_elastic_rejects_mismatched_warpData(aligned):
    X, Y, warpData = aligned
    with pytest.raises(ValueError, match="warpData"):
        mvBayes.mvCV(mockBayesModel, X[:20], Y[:20], warpData=warpData)


if __name__ == "__main__":
    pytest.main()
