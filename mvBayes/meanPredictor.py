"""Fast mean prediction of a fitted mvBayes, for one input at a time and many times over."""

import inspect
import warnings

import numpy as np

try:
    from numba import njit
except ImportError:  # optional: without it, NumPy does the calculation
    njit = None


class mvbMean:
    """
    Fast mean prediction of a fitted mvBayes, from `fit.meanPredictor(nDraw)`.

    `predict(X)` returns the response at the posterior mean of the basis coefficients,
    one row for each row of X, and `coefs(X)` those coefficients. For an elastic basis the
    responses are functions on the original time scale, with the alignment undone. The
    result is a fixed function of X, so it can stand in for a simulator, for example in a
    calibration.

    The means of the coefficients come from the models themselves. A model can offer a
    method

        p = model.meanPredictor(models, idxSamples)

    that returns an object whose `predict(X)` gives the posterior means of all the fits in
    the list `models` at the rows of X, one column per fit, or None if it cannot do that for
    these fits. `idxSamples` are the posterior samples to average over; a model that knows
    its mean without samples may ignore them. Models without the method, and those that
    return None, are asked for those samples with their ordinary `predict`, and the samples
    are averaged.

    With basisType 'jfpcah' the step from the coefficients to the functions is compiled if
    numba is installed.
    """

    def __init__(self, models, basis, args=None):
        """
        :param models: object with the method `predict` described above, or a list of fits
            whose own `predict` is called with the keyword arguments `args`
        :param basis: a fitted basisSetup or basisSetupElastic, or a dict with the elastic basis
            time, f, fmean, w, wmean: basis components x time points, and the means, for the
            aligned functions and the log-derivatives of the warping functions
        :param args: dict
        """
        self.models = models
        self.args = args or {}
        self.basis = basis
        if not isinstance(basis, dict):
            if getattr(basis, "basisType", None) != "jfpcah":
                return
            N, C = len(basis.basisConstruct.time), basis.basisConstruct.C
            basis = dict(time=basis.basisConstruct.time, f=basis.basis[:, :N], fmean=basis.Ycenter[:N],
                         w=basis.basis[:, N:] / C, wmean=basis.Ycenter[N:] / C)
            self.basis = basis
        # the mean has coefficient 1
        self._A = tuple(np.ascontiguousarray(np.vstack([basis[a], basis[b]]).T, dtype=float)
                        for a, b in (("f", "fmean"), ("w", "wmean")))
        self._time = np.array(basis["time"], dtype=float)

    def coefs(self, X):
        """Posterior mean of the basis coefficients, one row per row of X."""
        if not isinstance(self.models, (list, tuple)):
            return self.models.predict(X)
        return np.column_stack([np.mean(m.predict(X, **self.args), axis=0) for m in self.models])

    def predict(self, X):
        """Response at the mean coefficients, one row per row of X."""
        m = self.coefs(X)
        if isinstance(self.basis, dict):
            return (_curves if njit else _curvesNumpy)(np.ascontiguousarray(m, dtype=float), *self._A, self._time)
        b = self.basis
        Y = (m @ b.basis) * b.Yscale + b.Ycenter
        return b.toFunctions(Y) if hasattr(b, "toFunctions") else Y


def warpBack(fn, slope, time):
    """
    Functions on the original time scale, one per row, from the aligned functions `fn` and
    the derivatives `slope` of their warping functions, up to a factor.
    """
    # keep the warping functions strictly increasing, so they can be inverted
    slope = np.maximum(slope, 1e-8 * slope.max(axis=1, keepdims=True))
    gam = np.zeros_like(slope)
    gam[:, 1:] = np.cumsum((slope[:, 1:] + slope[:, :-1]) / 2, axis=1)
    gam /= gam[:, -1:]

    # fn(s) = f(gam(s)), so f is fn interpolated from the points gam(s)
    t01 = (time - time[0]) / (time[-1] - time[0])
    return np.array([np.interp(t01, gam[i], fn[i]) for i in range(fn.shape[0])])


def _curvesNumpy(M, Af, Aw, time):
    M = np.column_stack([M, np.ones(len(M))])
    W = M @ Aw.T
    return warpBack(M @ Af.T, np.exp(W - W.max(axis=1, keepdims=True)), time)


def _curves(M, Af, Aw, time):
    """The same as _curvesNumpy: M functions x components, Af and Aw time points x (components + 1)."""
    (n, K), N = M.shape, len(time)
    out, f, w, g = np.empty((n, N)), np.empty(N), np.empty(N), np.empty(N)
    for j in range(n):
        for i in range(N):
            u, v = 0.0, 0.0
            for l in range(K):
                u += Af[i, l] * M[j, l]
                v += Aw[i, l] * M[j, l]
            f[i], w[i] = u + Af[i, K], v + Aw[i, K]
        top, was = w.max(), 0.0
        for i in range(N):
            e = max(np.exp(w[i] - top), 1e-8)
            g[i] = g[i - 1] + was + e if i > 0 else 0.0
            was = e
        total, span = g[N - 1], time[N - 1] - time[0]
        for i in range(N):
            g[i] = time[0] + span * (g[i] / total)
        g[N - 1] = time[N - 1]
        k = 0
        for i in range(N):
            while k < N - 2 and g[k + 1] <= time[i]:
                k += 1
            out[j, i] = f[k] + (f[k + 1] - f[k]) * ((time[i] - g[k]) / (g[k + 1] - g[k]))
    return out


if njit:
    _curves = njit(cache=True, error_model="numpy")(_curves)


def fromFit(fit, nDraw, fast):
    """Called by the method meanPredictor of mvBayes."""
    if fit.basisInfo.basisType == "pns":
        raise ValueError("meanPredictor works with linear bases, not with 'pns'")
    bm = fit.bmList
    idx = np.floor(np.linspace(0, fit.nSamples - 1, min(nDraw, fit.nSamples)) + 0.5).astype(int)
    if fast and hasattr(bm[0], "meanPredictor") and all(type(m) is type(bm[0]) for m in bm):
        models = bm[0].meanPredictor(bm, idx)
        if models is not None:
            return mvbMean(models, fit.basisInfo)

    args, name = {}, fit.idxSamplesArg
    if name in inspect.signature(bm[0].predict).parameters:
        args = {name: idx}
    elif len(idx) < fit.nSamples:
        warnings.warn(f"'{name}' is not an argument of the bayesModel predict function, so the mean is over all "
                      "samples. Name it in idxSamplesArg.", stacklevel=3)
    out = mvbMean(bm, fit.basisInfo, args)
    x = np.asarray(fit.X)[:1]
    if not np.allclose(out.coefs(x), out.coefs(x), rtol=1e-10, atol=0):
        warnings.warn(f"predict of '{type(bm[0]).__name__}' draws new samples at each call, so the prediction is "
                      "not a fixed function of the inputs.", stacklevel=3)
    return out
