"""meanPredictor against predict()."""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from mvBayes import mvBayes, mvBayesElastic, mvbMean
from mvBayes.meanPredictor import _curves, _curvesNumpy, fromFit

RNG = np.random.default_rng(0)
X, x = RNG.random((30, 3)), RNG.random((5, 3))
TT = np.linspace(2, 9, 60)
Y = np.array([(1 + a) * np.exp(-((TT - 4 - 2 * b) ** 2)) + c * TT / 9 for a, b, c in X])


class Linear:
    def __init__(self, X, y):
        A = np.column_stack([np.ones(len(X)), X])
        self.beta = np.linalg.lstsq(A, y, rcond=None)[0] + 0.01 * RNG.standard_normal((5, A.shape[1]))
        self.samples = SimpleNamespace(residSD=np.ones(5))

    def predict(self, Xtest, idxSamples=slice(None)):
        return self.beta[idxSamples] @ np.column_stack([np.ones(len(Xtest)), Xtest]).T


class FastLinear(Linear):
    """With a fast mean, which it refuses for two inputs."""

    def meanPredictor(self, models, idxSamples):
        if self.beta.shape[1] == 3:
            return None
        beta = np.array([m.beta[idxSamples].mean(axis=0) for m in models])
        return SimpleNamespace(predict=lambda X: np.column_stack([np.ones(len(X)), X]) @ beta.T)


@pytest.mark.parametrize("model", [Linear, FastLinear])
@pytest.mark.parametrize("p", [2, 3])
def test_linear_basis(model, p):
    fit = mvBayes(model, X[:, :p], Y, nBasis=4, scale=True)
    want = fit.predict(x[:, :p], idxSamples=[0, 2, 4]).mean(axis=0)
    m = fit.meanPredictor(3)
    assert isinstance(m.models, list) == (model is Linear or p == 2)
    for m in (m, fit.meanPredictor(3, fast=False)):
        np.testing.assert_allclose(m.predict(x[:, :p]), want, atol=1e-12)
        np.testing.assert_allclose(m.predict(x[1:2, :p]), want[1:2], atol=1e-12)


@pytest.mark.parametrize("basisType", ["jfpca", "jfpcah"])
def test_elastic_basis(basisType):
    fs = pytest.importorskip("fdasrsf")
    w = fs.fdawarp(Y.T, TT)
    w.srsf_align()
    fit = mvBayesElastic(FastLinear, X, Y, warpData=w, basisType=basisType, nBasis=4)
    m = fit.meanPredictor()
    np.testing.assert_allclose(m.predict(x), fit.basisInfo.toFunctions(fit.predict(x).mean(axis=0)), atol=1e-10)


def test_compiled_curve():
    """Also with warps so steep that their slopes are limited."""
    time = np.linspace(-1, 3, 80)
    for steep in (1, 8, 40):
        b = dict(time=time, f=RNG.standard_normal((3, 80)), fmean=RNG.standard_normal(80),
                 w=steep / 3 * RNG.standard_normal((3, 80)), wmean=RNG.standard_normal(80))
        m = mvbMean(SimpleNamespace(predict=lambda X: X), b)
        M = RNG.standard_normal((6, 3))
        want = _curvesNumpy(M, *m._A, time)
        np.testing.assert_allclose(m.predict(M), want, atol=1e-6)  # almost vertical pieces magnify rounding
        np.testing.assert_allclose(getattr(_curves, "py_func", _curves)(M, *m._A, time), want, atol=1e-6)


class NoIndex(Linear):
    def predict(self, Xtest):
        return super().predict(Xtest)


class Noisy(Linear):
    def predict(self, Xtest, idxSamples=slice(None)):
        return super().predict(Xtest, idxSamples) + RNG.standard_normal()


def test_warnings_and_pickle():
    with pytest.warns(UserWarning, match="not an argument"):
        mvBayes(NoIndex, X, Y, nBasis=2).meanPredictor(2)
    with pytest.warns(UserWarning, match="new samples at each call"):
        mvBayes(Noisy, X, Y, nBasis=2).meanPredictor(2)
    m = mvBayes(Linear, X, Y, nBasis=2).meanPredictor()
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(x), m.predict(x))
    with pytest.raises(ValueError, match="pns"):
        fromFit(SimpleNamespace(basisInfo=SimpleNamespace(basisType="pns")), 100, True)
