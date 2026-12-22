"""Homography estimation written from scratch: normalised DLT, RANSAC, Gauss-Newton polish."""
import numpy as np


def project(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    w = p[:, 2:]
    return p[:, :2] / np.where(abs(w) < 1e-12, 1e-12, w)


def _normaliser(pts):
    c = pts.mean(0)
    s = np.sqrt(2) / max(np.linalg.norm(pts - c, axis=1).mean(), 1e-9)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def dlt(src, dst):
    """Least-squares H with dst ~ H src (needs at least 4 points)."""
    T1, T2 = _normaliser(src), _normaliser(dst)
    (x, y), (u, v) = project(T1, src).T, project(T2, dst).T
    o, z = np.ones_like(x), np.zeros_like(x)
    A = np.empty((2 * len(x), 9))
    A[0::2] = np.c_[-x, -y, -o, z, z, z, u * x, u * y, u]
    A[1::2] = np.c_[z, z, z, -x, -y, -o, v * x, v * y, v]
    H = np.linalg.inv(T2) @ np.linalg.svd(A)[2][-1].reshape(3, 3) @ T1
    return H / H[2, 2]


def refine(H, src, dst, iters=8):
    """Gauss-Newton on the reprojection error; the DLT only minimises an algebraic one."""
    h = (H / H[2, 2]).ravel()[:8]
    x, y = src.T
    for _ in range(iters):
        w = h[6] * x + h[7] * y + 1
        u, v = (h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w
        z, o = np.zeros_like(x), np.ones_like(x)
        J = np.vstack([np.c_[x, y, o, z, z, z, -u * x, -u * y], np.c_[z, z, z, x, y, o, -v * x, -v * y]]) / np.r_[w, w][:, None]
        r = np.r_[dst[:, 0] - u, dst[:, 1] - v]
        step = np.linalg.lstsq(J, r, rcond=None)[0]
        h = h + step
        if np.abs(step).max() < 1e-10:
            break
    return np.append(h, 1).reshape(3, 3)


def _degenerate(p):
    """True if three of the four sample points are almost collinear."""
    for i in range(4):
        a, b, c = np.delete(p, i, 0)
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 50:
            return True
    return False


def ransac(src, dst, thresh=3.0, confidence=0.999, max_iters=3000, seed=0):
    """Robust H. Returns (H, inlier mask) or (None, empty mask)."""
    n = len(src)
    none = np.zeros(n, bool)
    if n < 4:
        return None, none
    src, dst = src.astype(float), dst.astype(float)
    rng = np.random.default_rng(seed)
    best, need, i = none, max_iters, 0
    while i < min(need, max_iters):
        i += 1
        s = rng.choice(n, 4, replace=False)
        if _degenerate(src[s]) or _degenerate(dst[s]):
            continue
        try:
            H = dlt(src[s], dst[s])
        except np.linalg.LinAlgError:
            continue
        ok = ((project(H, src) - dst) ** 2).sum(1) < thresh ** 2
        if ok.sum() > best.sum():
            best = ok
            p = ok.mean()
            need = np.log(1 - confidence) / np.log(1 - min(p ** 4, 1 - 1e-12)) if p < 1 else i
    if best.sum() < 4:
        return None, none
    for _ in range(3):      # refit on all inliers, then re-select them
        H = refine(dlt(src[best], dst[best]), src[best], dst[best])
        ok = ((project(H, src) - dst) ** 2).sum(1) < thresh ** 2
        if ok.sum() < 4 or (ok == best).all():
            break
        best = ok
    return H, best
