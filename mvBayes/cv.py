import numpy as np
import time
import mvBayes as mb
from scipy.stats import multivariate_normal
from scipy.spatial.distance import pdist

from .extdepth import _extdepthRegion


def _crps_sorted_1d(samples, y_true):
    """
    Compute exact CRPS from univariate empirical predictive samples using sorting.

    Parameters
    ----------
    samples : np.ndarray
        1D array of predictive samples.
    y_true : float
        Observed scalar response.

    Returns
    -------
    float
        Exact CRPS.
    """
    x = np.sort(np.asarray(samples).ravel())
    s = x.size

    term1 = np.mean(np.abs(x - y_true))
    coeff = 2 * np.arange(1, s + 1) - s - 1
    term2 = np.sum(coeff * x) / (s ** 2)

    return term1 - term2


def _avg_crps_sorted(samples, y_true):
    """
    Compute average marginal CRPS across multivariate dimensions.

    Parameters
    ----------
    samples : np.ndarray
        Array of shape (nSamples, q), predictive samples for one observation.
    y_true : np.ndarray
        Array of shape (q,), observed multivariate response.

    Returns
    -------
    float
        Average marginal CRPS across dimensions.
    """
    samples = np.asarray(samples)
    y_true = np.asarray(y_true).ravel()

    q = samples.shape[1]
    out = 0.0
    for j in range(q):
        out += _crps_sorted_1d(samples[:, j], y_true[j])

    return out / q


def _energy_score(samples, y_true):
    """
    Compute the energy score from multivariate empirical predictive samples.

    ES = E||X - y|| - 0.5 E||X - X'||, with X, X' independent predictive draws.

    Parameters
    ----------
    samples : np.ndarray
        Array of shape (nSamples, q), predictive samples for one observation.
    y_true : np.ndarray
        Array of shape (q,), observed multivariate response.

    Returns
    -------
    float
        Energy score.
    """
    samples = np.asarray(samples)
    y_true = np.asarray(y_true).ravel()
    s = samples.shape[0]

    term1 = np.mean(np.sqrt(np.sum((samples - y_true) ** 2, axis=1)))
    # mean over the full s x s distance matrix (diagonal included)
    term2 = 0.5 * 2 * np.sum(pdist(samples)) / (s ** 2)

    return term1 - term2


def mvCV(
    bayesModel,
    X,
    Y,
    nTrain=None,
    nTest=None,
    nRep=1,
    seed=None,
    coverageTarget=0.95,
    idxSamples="default",
    uqTruncMethod="gaussian",
    kFolds=None,
    intervalType="euclidean",
    warpData=None,
    **kwargs
):
    """
    Cross-Validation (CV) of a Multivariate Bayesian Regression Model
    
    Parameters:
        bayesModel: A Bayesian regression model-fitting function, with first argument taking an nxp input matrix and second argument taking an n-vector of numeric responses.
        X: A matrix of predictors of dimension nxp, where n is the total number of examples (including training and test sets) and p is the number of inputs (features).
        Y: A response matrix of dimension nxq, where q is the number of multivariate/functional responses.
        nTrain: Number of examples to use in the training set. Only used when kFolds is None. If None, nTrain = n - nTest; unless nTest is also None, in which case nTrain = ceil(n/2).
        nTest: Number of examples to use in the test set. Only used when kFolds is None. If None, nTest = n - nTrain.
        nRep: Number of repetitions of CV process. Only used when kFolds is None.
        seed: Randomization seed, for replication of the train/test split. If None, no seed is set.
        coverageTarget: Level of coverage desired (default: 0.95).
        idxSamples: Which samples to use in CV (default: "all").
        uqTruncMethod: Method to use for UQ truncation ("gaussian" or "empirical").
        kFolds: Number of test sets to partition data into (k-fold CV). If None (default), test sets are instead formed by random sample, via nRep, nTrain and nTest.
        intervalType: Type of prediction interval used for coverage, intervalWidth and intervalScore. "euclidean" (default) uses the Euclidean distance from the posterior median, and "extdepth" uses the simultaneous central region given by extremal depth (Narisetty and Nair, 2016).
        warpData: fdasrsf.fdawarp object aligning the rows of Y. If supplied, mvBayesElastic is used instead of mvBayes, each fold uses the corresponding columns of warpData, and all metrics are computed on the joint (aligned function, warping function) vectors.
        **kwargs: Additional arguments to mvBayes (or mvBayesElastic), including arguments to bayesModel.
    
    Returns:
        A dictionary containing the out-of-sample RMSE, average marginal CRPS, energy score, fitting and prediction times, and other metrics for each replication.
    """
    # Setup
    n, p = X.shape
    alpha = 1 - coverageTarget

    if uqTruncMethod not in ("gaussian", "empirical"):
        raise ValueError("uqTruncMethod must be 'gaussian' or 'empirical'")

    if intervalType not in ("euclidean", "extdepth"):
        raise ValueError("intervalType must be 'euclidean' or 'extdepth'")

    if warpData is not None and warpData.fn.shape[1] != n:
        raise ValueError("warpData must contain one aligned function per row of Y")

    if kFolds is None:
        if nTest is None:
            if nTrain is None:
                nTest = n // 2  # half in test set
                nTrain = n - nTest
            elif nTrain >= n:
                raise ValueError("Must have nTrain < nrow(X)")
            else:
                nTest = n - nTrain
        else:
            if nTest >= n:
                raise ValueError("Must have nTest < nrow(X)")
            elif nTrain is None:
                nTrain = n - nTest
            elif nTrain + nTest > n:
                raise ValueError("Must have nTrain + nTest <= n")

        # Get fold indices (nTrain is honored as given: it may be smaller than
        # n - nTest, in which case the training set is a subsample)
        np.random.seed(seed)
        idxTest = [np.random.choice(n, size=nTest, replace=False) for _ in range(nRep)]
        idxTrain = [np.random.choice(np.setdiff1d(np.arange(n), idx), size=nTrain, replace=False) for idx in idxTest]
        np.random.seed(None)  # Reset seed
    else:
        if kFolds < 2 or kFolds > n:
            raise ValueError("Must have 2 <= kFolds <= nrow(X)")
        nRep = kFolds
        idxTest = [np.arange(r, n, kFolds) for r in range(kFolds)]
        idxTrain = [np.setdiff1d(np.arange(n), idx) for idx in idxTest]
        nTest = [len(idx) for idx in idxTest]
        nTrain = [len(idx) for idx in idxTrain]

    # Run CV
    rmse = np.zeros(nRep)
    rSquared = np.zeros(nRep)
    crps = np.zeros(nRep)
    energyScore = np.zeros(nRep)
    coverage = np.zeros(nRep)
    intervalWidth = np.zeros(nRep)
    intervalScore = np.zeros(nRep)
    fitTime = np.zeros(nRep)
    predictTime = np.zeros(nRep)

    for r in range(nRep):
        # Set up train/test split
        Xtrain, Ytrain = X[idxTrain[r], :], Y[idxTrain[r], :]
        Xtest, Ytest = X[idxTest[r], :], Y[idxTest[r], :]

        # Fit models
        startFit = time.time()
        if warpData is None:
            fit = mb.mvBayes(bayesModel, Xtrain, Ytrain, **kwargs)
        else:
            fit = mb.mvBayesElastic(
                bayesModel, Xtrain, Ytrain, warpData=warpData, idx=idxTrain[r], **kwargs
            )
        fitTime[r] = time.time() - startFit

        # Predict
        startPred = time.time()
        preds = fit.predict(Xtest, idxSamples=idxSamples)
        predictTime[r] = time.time() - startPred

        Yhat = np.median(preds, axis=0)

        if warpData is not None:
            # Elastic predictions are joint (amplitude, phase) vectors
            Ytest = fit.basisInfo.jointFromWarpData(warpData, idxTest[r])

        # Calculate RMSE and R-squared
        rmse[r] = np.sqrt(np.mean((Ytest - Yhat) ** 2))
        rSquared[r] = 1 - np.mean((Ytest - Yhat) ** 2) / np.mean((Ytest - np.mean(fit.basisInfo._Y, axis=0)) ** 2)

        # Get truncation error for UQ
        if uqTruncMethod == "gaussian":
            truncErrorVar = np.atleast_2d(np.cov(fit.basisInfo.truncError, rowvar=False))
            truncError = multivariate_normal.rvs(
                mean=np.zeros(truncErrorVar.shape[0]),
                cov=truncErrorVar,
                size=np.prod(preds.shape[:2])
            ).reshape(preds.shape)
        elif uqTruncMethod == "empirical":
            idxResample = np.random.choice(
                fit.basisInfo.truncError.shape[0],
                size=np.prod(preds.shape[:2]),
                replace=True
            )
            truncError = fit.basisInfo.truncError[idxResample, :].reshape(preds.shape)
        preds += truncError
        del truncError

        # Get regression error for UQ
        coefsResidError = np.zeros(preds.shape[:2] + (fit.basisInfo.nBasis, ))
        for k in range(fit.basisInfo.nBasis):
            residSD = np.repeat(
                fit.bmList[k].samples.residSD,
                preds.shape[1]
            ).reshape(preds.shape[:2])
            coefsResidError[:, :, k] = np.random.normal(
                0.0,
                residSD,
                preds.shape[:2]
            )
        residError = (coefsResidError @ fit.basisInfo.basis) * fit.basisInfo.Yscale
        del coefsResidError
        preds += residError
        del residError

        # Calculate average marginal CRPS and energy score
        nObs = preds.shape[1]
        crps_vals = np.zeros(nObs)
        es_vals = np.zeros(nObs)
        for i in range(nObs):
            crps_vals[i] = _avg_crps_sorted(preds[:, i, :], Ytest[i, :])
            es_vals[i] = _energy_score(preds[:, i, :], Ytest[i, :])
        crps[r] = np.mean(crps_vals)
        energyScore[r] = np.mean(es_vals)

        # Calculate UQ metrics
        if intervalType == "euclidean":
            # Distance from posterior median
            distBound = np.zeros(nObs)
            for idx in range(nObs):
                distSamples = np.sqrt(np.mean((preds[:, idx, :] - Yhat[idx, :]) ** 2, axis=1))
                distBound[idx] = np.quantile(distSamples, coverageTarget)
            distTest = np.sqrt(np.mean((Ytest - Yhat) ** 2, axis=1))

            distRatio = distTest / distBound
            coverage[r] = np.mean(distRatio <= 1)
            intervalWidth[r] = np.exp(np.mean(np.log(distBound)))
            intervalScore[r] = intervalWidth[r] * np.exp(np.mean(np.log(distRatio) * (distRatio > 1)) / alpha)
        else:
            lower, upper = _extdepthRegion(preds, alpha)
            coverage[r] = np.mean(np.all((Ytest >= lower) & (Ytest <= upper), axis=1))
            intervalWidth[r] = np.exp(np.mean(np.log(np.mean(upper - lower, axis=1))))

            # Largest distance from the center of the region, relative to its
            # half width (floored to avoid division by zero)
            halfWidth = np.maximum(0.5 * (upper - lower), np.finfo(float).eps)
            ratio = np.max(np.abs(Ytest - 0.5 * (lower + upper)) / halfWidth, axis=1)
            intervalScore[r] = intervalWidth[r] * np.exp(np.mean(np.log(np.maximum(ratio, 1))) / alpha)

    # Output results
    out = {
        "rmse": rmse,
        "rSquared": rSquared,
        "crps": crps,
        "energyScore": energyScore,
        "coverageTarget": coverageTarget,
        "coverage": coverage,
        "intervalWidth": intervalWidth,
        "intervalScore": intervalScore,
        "fitTime": fitTime,
        "predictTime": predictTime,
        "effectiveArgs": {
            "nTrain": nTrain,
            "nTest": nTest,
            "nRep": nRep,
            "kFolds": kFolds,
            "seed": seed,
            "coverageTarget": coverageTarget,
            "idxSamples": idxSamples,
            "uqTruncMethod": uqTruncMethod,
            "intervalType": intervalType
        }
    }

    return out
