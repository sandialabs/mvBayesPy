import numpy as np
from scipy.stats import rankdata


def _extremalDepth(x):
    """
    Extremal depth of each row of x with respect to all rows (Narisetty and
    Nair, 2016).

    Curves are ordered by their pointwise depths, from the lowest depth up; a
    curve's extremal depth is the proportion of curves that are at most as deep.
    Tied curves have equal depth.

    Parameters
    ----------
    x : np.ndarray
        Array of shape (nSamples, q), one curve per row.

    Returns
    -------
    np.ndarray
        Array of shape (nSamples,) of extremal depths in (0, 1].
    """
    x = np.asarray(x)
    if np.isnan(x).any():
        raise ValueError("Extremal depth cannot be computed with missing values.")
    n = x.shape[0]

    # Pointwise depth, up to scaling: -|#below - #above|
    below = rankdata(x, method="min", axis=0) - 1
    above = n - rankdata(x, method="max", axis=0)
    pointwise = -np.abs(below - above)

    # Comparing depth distributions from the lowest level up is the same as
    # comparing the sorted pointwise depths lexicographically.
    pointwise = np.sort(pointwise, axis=1)
    order = np.lexsort(pointwise.T[::-1])  # lexsort's last key is the primary one
    pointwise = pointwise[order]

    isNew = np.any(pointwise[1:] != pointwise[:-1], axis=1)
    group = np.concatenate(([0], np.cumsum(isNew)))

    depth = np.empty(n)
    depth[order] = np.cumsum(np.bincount(group))[group] / n
    return depth


def _extdepthRegion(preds, alpha=0.05):
    """
    Simultaneous central region of posterior predictive curves: the pointwise
    envelope of the curves whose extremal depth exceeds alpha.

    Parameters
    ----------
    preds : np.ndarray
        Array of shape (nSamples, nTest, q).
    alpha : float
        One minus the target coverage, in [0, 1).

    Returns
    -------
    lower, upper : np.ndarray
        Arrays of shape (nTest, q).
    """
    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")

    _, nTest, q = preds.shape
    lower = np.empty((nTest, q))
    upper = np.empty((nTest, q))
    for i in range(nTest):
        # The deepest curve has depth 1 > alpha, so some curve is always kept
        kept = preds[_extremalDepth(preds[:, i, :]) > alpha, i, :]
        lower[i] = kept.min(axis=0)
        upper[i] = kept.max(axis=0)
    return lower, upper
