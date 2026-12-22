"""Unordered photos -> one panorama."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .blend import feather, gains, multiband
from .features import detect, match
from .homography import project, ransac


class StitchError(RuntimeError):
    pass


@dataclass
class Pair:
    i: int
    j: int
    H: np.ndarray            # maps points of image j into image i
    matches: int
    inliers: int
    rms: float
    pts_i: np.ndarray = None
    pts_j: np.ndarray = None
    mask: np.ndarray = None


@dataclass
class Result:
    panorama: np.ndarray
    order: list              # image indices from left to right
    reference: int
    pairs: dict
    transforms: dict         # image index -> homography into the panorama
    dropped: list = field(default_factory=list)
    focal: float | None = None


def estimate_pairs(images, ratio=0.75, thresh=3.0, min_inliers=20):
    """Match every pair and keep the geometrically verified ones."""
    feats = [detect(im) for im in images]
    pairs = {}
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            m = match(feats[j][1], feats[i][1], ratio)
            if len(m) < 8:
                continue
            pj, pi = feats[j][0][m[:, 0]], feats[i][0][m[:, 1]]
            H, ok = ransac(pj, pi, thresh)
            # Brown & Lowe's test: inliers must exceed what chance would give
            if H is None or ok.sum() < max(min_inliers, 8 + 0.3 * len(m)) or not plausible(H, images[j].shape):
                continue
            rms = float(np.sqrt(((project(H, pj[ok]) - pi[ok]) ** 2).sum(1).mean()))
            pairs[i, j] = Pair(i, j, H, len(m), int(ok.sum()), rms, pi, pj, ok)
    return pairs


def plausible(H, shape):
    """Reject homographies that flip or collapse the image."""
    h, w = shape[:2]
    box = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    if (np.c_[box, np.ones(4)] @ H[2] <= 0.05).any():
        return False
    q = project(H, box)
    area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
    return 0.1 < area / (w * h) < 10


def spanning_tree(n, pairs):
    """Maximum spanning tree over inlier counts: which neighbour to trust for each photo."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree = {k: [] for k in range(n)}
    for (i, j), p in sorted(pairs.items(), key=lambda kv: -kv[1].inliers):
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
            tree[i].append(j)
            tree[j].append(i)
    comps = {}
    for k in range(n):
        comps.setdefault(find(k), []).append(k)
    return tree, max(comps.values(), key=len)


def walk(tree, root):
    """(node, parent) pairs in breadth-first order plus the depth of every node."""
    seen, depth, queue = [(root, None)], {root: 0}, [root]
    while queue:
        a = queue.pop(0)
        for b in tree[a]:
            if b not in depth:
                depth[b] = depth[a] + 1
                seen.append((b, a))
                queue.append(b)
    return seen, depth


def chain(tree, members, pairs):
    """Homography of every photo into the most central one (smallest tree depth)."""
    ref = min(members, key=lambda r: (max(walk(tree, r)[1].values()), sum(walk(tree, r)[1].values())))
    T = {ref: np.eye(3)}
    for node, par in walk(tree, ref)[0][1:]:
        H = pairs[par, node].H if (par, node) in pairs else np.linalg.inv(pairs[node, par].H)
        T[node] = T[par] @ H
        T[node] /= T[node][2, 2]
    return ref, T


def focal_from_homographies(pairs, shape):
    """Focal length (px) from H = K R K^-1 for a camera that only rotates (Szeliski 2006)."""
    h, w = shape[:2]
    C = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1.0]])
    found = []
    for p in pairs.values():
        M = np.linalg.inv(C) @ p.H @ C
        M = M / np.cbrt(np.linalg.det(M))
        a, b, c, d, e, f, g, k, i = M.ravel()
        for num, den in ((-(a * b + d * e), g * k), (a * a + d * d - b * b - e * e, k * k - g * g)):
            if abs(den) > 1e-12 and num / den > 0:
                F = np.sqrt(num / den)
                if 0.3 * w < F < 10 * w:
                    found.append(F)
    return float(np.median(found)) if found else None


def to_cylinder(img, f):
    """Warp a photo onto a cylinder of radius f. Rotation becomes a sideways shift,
    so panoramas wider than about 120 degrees stay finite."""
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
    half = int(f * np.arctan(cx / f))
    W = 2 * half
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(h, dtype=np.float32))
    th = (xx - half) / f
    mx = (f * np.tan(th) + cx).astype(np.float32)
    my = ((yy - cy) / np.cos(th) + cy).astype(np.float32)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ok = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    return out, ok.astype(np.uint8) * 255


def render(images, masks, T, max_pixels=40e6):
    """Inverse-warp every image onto a common canvas."""
    corners = []
    for k, H in T.items():
        h, w = images[k].shape[:2]
        corners.append(project(H, np.array([[0, 0], [w, 0], [w, h], [0, h]], float)))
    allc = np.vstack(corners)
    lo, hi = np.floor(allc.min(0)), np.ceil(allc.max(0))
    size = (hi - lo).astype(int)
    if size.prod() > max_pixels:
        raise StitchError("panorama is too wide for a flat projection, use --projection cylindrical")
    shift = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]])
    warped, wmasks, final = {}, {}, {}
    for k, H in T.items():
        final[k] = shift @ H
        # warpPerspective inverts the matrix and samples the source for every output pixel
        warped[k] = cv2.warpPerspective(images[k], final[k], tuple(map(int, size)), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
        wmasks[k] = cv2.warpPerspective(masks[k], final[k], tuple(map(int, size)), flags=cv2.INTER_NEAREST)
    return warped, wmasks, final


def crop_valid(pano, mask):
    """Largest axis-aligned rectangle without black corners (histogram method)."""
    s = max(1, max(mask.shape) // 600)
    m = cv2.erode(mask, np.ones((3, 3), np.uint8))[::s, ::s] > 0
    height = np.zeros(m.shape[1], int)
    best, box = 0, None
    for y, row in enumerate(m):
        height = np.where(row, height + 1, 0)
        stack = []
        for x in range(len(height) + 1):
            cur = height[x] if x < len(height) else 0
            start = x
            while stack and stack[-1][1] >= cur:
                start, hh = stack.pop()
                if hh * (x - start) > best:
                    best, box = hh * (x - start), (start, y - hh + 1, x, y + 1)
            stack.append((start, cur))
    if box is None:
        return pano
    x0, y0, x1, y1 = [v * s for v in box]
    return pano[y0:y1, x0:x1]


def stitch(images, ratio=0.75, projection="auto", blend="multiband", compensate=True, crop=True):
    """Stitch photos given in ANY order. Photos that match nothing are dropped."""
    if len(images) < 2:
        raise StitchError("need at least two photos")
    pairs = estimate_pairs(images, ratio)
    if not pairs:
        raise StitchError("no two photos overlap enough")
    tree, members = spanning_tree(len(images), pairs)
    ref, T = chain(tree, members, pairs)
    focal, masks = None, [np.full(i.shape[:2], 255, np.uint8) for i in images]

    if projection == "auto":
        # A flat projection stretches the sides; switch once any photo grows more than 3x or folds over.
        def growth(k):
            h, w = images[k].shape[:2]
            return 1.0 if plausible(T[k], (h, w)) and area_ratio(T[k], h, w) < 3 else np.inf
        projection = "flat" if all(np.isfinite(growth(k)) for k in T) else "cylindrical"
    if projection == "cylindrical":
        focal = focal_from_homographies({k: p for k, p in pairs.items() if k[0] in T and k[1] in T},
                                        images[ref].shape) or 1.2 * images[ref].shape[1]
        images, masks = map(list, zip(*[to_cylinder(i, focal) for i in images]))
        pairs = estimate_pairs(images, ratio) or pairs
        tree, members = spanning_tree(len(images), pairs)
        ref, T = chain(tree, members, pairs)

    warped, wmasks, final = render(images, masks, T)
    keys = sorted(T)
    ims, mks = [warped[k] for k in keys], [wmasks[k] for k in keys]
    if compensate:
        ims = [np.clip(im.astype(np.float32) * g, 0, 255).astype(np.uint8) for im, g in zip(ims, gains(ims, mks))]
    if blend == "none":
        pano = np.zeros_like(ims[0])
        for im, mk in zip(ims, mks):
            pano[mk > 0] = im[mk > 0]
    else:
        pano = (multiband if blend == "multiband" else feather)(ims, mks)
    if crop:
        pano = crop_valid(pano, np.max(mks, 0))

    def centre_x(k):
        h, w = images[k].shape[:2]
        return project(final[k], np.array([[w / 2, h / 2]]))[0, 0]
    order = sorted(T, key=centre_x)
    return Result(pano, order, ref, pairs, final, [k for k in range(len(images)) if k not in T], focal)


def area_ratio(H, h, w):
    q = project(H, np.array([[0, 0], [w, 0], [w, h], [0, h]], float))
    return abs(0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])) / (w * h)
