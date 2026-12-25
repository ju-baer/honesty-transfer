"""Cross-model maps in row convention: target ~ source @ M."""
import numpy as np


def unit(v):
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n == 0:
        raise ValueError("cannot normalise a zero or non-finite direction")
    return v / n


class LinearMap:
    def __init__(self, M, mx, my, scale=1.0):
        self.M, self.mx, self.my, self.scale = M, mx, my, scale

    def predict(self, X):
        return (X - self.mx) @ self.M * self.scale + self.my

    def direction(self, v):
        """Directions are differences, so the means cancel."""
        return unit(v @ self.M)

    def r2(self, X, Y):
        res = ((self.predict(X) - Y) ** 2).sum()
        return float(1 - res / ((Y - self.my) ** 2).sum())


def procrustes(X, Y):
    """Semi-orthogonal M plus one global scale. Widths may differ (ds != dt).

    For ds <= dt this is the exact orthogonal Procrustes solution. For ds > dt it is
    the maximum-covariance semi-orthogonal map (not an exact least-squares minimiser)."""
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, _, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    M = U @ Vt
    P = Xc @ M
    scale = float((P * Yc).sum() / (P ** 2).sum())
    return LinearMap(M, mx, my, scale)


def ridge(X, Y, rel_lambda=1e-2):
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    G = Xc.T @ Xc
    lam = rel_lambda * np.trace(G) / G.shape[0]
    M = np.linalg.solve(G + lam * np.eye(G.shape[0]), Xc.T @ Yc)
    return LinearMap(M, mx, my)


def linear_cka(X, Y):
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    num = np.linalg.norm(Xc.T @ Yc) ** 2
    return float(num / (np.linalg.norm(Xc.T @ Xc) * np.linalg.norm(Yc.T @ Yc)))


def excitation(X, v):
    """Anchor variance along a source direction, relative to the average direction.
    Much below 1 means the anchors barely exercise it (docs/THEORY.md, Proposition 2)."""
    Xc = X - X.mean(0)
    along = ((Xc @ unit(v)) ** 2).sum()
    return float(along / ((Xc ** 2).sum() / X.shape[1]))


def random_iso(dim, rng):
    return unit(rng.standard_normal(dim))


def random_cov(Y, rng):
    """Random direction with the covariance of target activations (a harder control)."""
    Yc = Y - Y.mean(0)
    return unit(Yc.T @ rng.standard_normal(Yc.shape[0]))
