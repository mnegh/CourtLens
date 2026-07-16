"""Appearance descriptors for player re-identification.

A descriptor is two L1-normalized hue-saturation histograms (torso band +
legs band of the player box), concatenated. H-S only — dropping value makes
near/far lighting differences mostly cancel, which matters because the same
person must match across court ends. Regions come from pose keypoints when
the shoulder/hip joints are confident, else from fixed bands of the box
(the box always exists, so every kept detection gets a descriptor unless
its region degenerates to a sliver).

Known limit, by design: pro teammates in identical kit are inseparable by
appearance — identity chaining keeps position continuity as the fallback
signal there (see players._assign_identities).
"""

import cv2
import numpy as np

H_BINS, S_BINS, V_BINS = 12, 4, 3
HS = H_BINS * S_BINS
BINS = HS + V_BINS  # per region
# hue-saturation carries most identity and is robust to the near/far
# lighting difference; the coarse soft-binned value block (small weight)
# is what separates black kit from white kit — both are low-saturation
# and identical in H-S alone. Each sub-block is L1-normalized on its own
# and Hellinger distances combine LINEARLY (never concatenate blocks into
# one distribution: under the Hellinger square root a fully-mismatched
# 0.2-mass block alone would cost ~0.32 — more than the merge cut).
W_HS, W_V = 0.8, 0.2
MIN_KP_SCORE = 0.3
# torso dominates: shirts differ more than shorts/skin, and the legs band
# picks up court-floor pixels on lunges
W_TORSO, W_LEGS = 0.65, 0.35
# (block, weight) slices of a per-region descriptor
_REGION_BLOCKS = ((slice(0, HS), W_HS), (slice(HS, BINS), W_V))
_BLOCKS = [
    (slice(r * BINS + b.start, r * BINS + b.stop), wr * wb)
    for r, wr in ((0, W_TORSO), (1, W_LEGS))
    for b, wb in _REGION_BLOCKS
]


def _hist(img: np.ndarray) -> np.ndarray | None:
    if img.shape[0] < 4 or img.shape[1] < 4:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [H_BINS, S_BINS],
                      [0, 180, 0, 256]).ravel().astype(np.float64)
    if hs.sum() <= 0:
        return None
    # soft-binned V: linear split between the two nearest bins, so a small
    # global brightness shift moves mass gradually instead of jumping bins
    pos = hsv[:, :, 2].ravel().astype(np.float64) / 256.0 * V_BINS - 0.5
    i0 = np.clip(np.floor(pos).astype(int), 0, V_BINS - 1)
    i1 = np.clip(i0 + 1, 0, V_BINS - 1)
    frac = np.clip(pos - np.floor(pos), 0.0, 1.0)
    v = np.zeros(V_BINS)
    np.add.at(v, i0, 1.0 - frac)
    np.add.at(v, i1, frac)
    return np.concatenate([hs / hs.sum(), v / v.sum()])


def _clamp_region(frame: np.ndarray, x1, y1, x2, y2) -> np.ndarray:
    x1 = int(max(x1, 0))
    y1 = int(max(y1, 0))
    x2 = int(min(x2, frame.shape[1]))
    y2 = int(min(y2, frame.shape[0]))
    return frame[y1:y2, x1:x2]


def describe(frame: np.ndarray, box: list,
             kps: np.ndarray | None = None) -> np.ndarray | None:
    """(2*BINS,) descriptor for a player detection, or None if degenerate.

    `box` is [x1, y1, x2, y2] and `kps` 17x3, both in frame coordinates.
    """
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    torso_r = None
    if kps is not None:
        pts = kps[[5, 6, 11, 12]]  # shoulders + hips
        if np.all(pts[:, 2] >= MIN_KP_SCORE):
            tx1, ty1 = pts[:, 0].min(), pts[:, 1].min()
            tx2, ty2 = pts[:, 0].max(), pts[:, 1].max()
            mx, my = 0.1 * (tx2 - tx1), 0.1 * (ty2 - ty1)
            torso_r = _clamp_region(frame, tx1 - mx, ty1 - my,
                                    tx2 + mx, ty2 + my)
    if torso_r is None or torso_r.size == 0:
        torso_r = _clamp_region(frame, x1 + 0.2 * w, y1 + 0.12 * h,
                                x2 - 0.2 * w, y1 + 0.55 * h)
    legs_r = _clamp_region(frame, x1 + 0.2 * w, y1 + 0.55 * h,
                           x2 - 0.2 * w, y2 - 0.03 * h)
    torso = _hist(torso_r)
    if torso is None:
        return None
    legs = _hist(legs_r)
    if legs is None:  # uninformative, distance ~const
        legs = np.concatenate([np.full(HS, 1.0 / HS),
                               np.full(V_BINS, 1.0 / V_BINS)])
    return np.concatenate([torso, legs])


def mean_desc(descs: list[np.ndarray]) -> np.ndarray | None:
    """Average descriptors, renormalizing each block to a distribution."""
    if not descs:
        return None
    m = np.mean(descs, axis=0)
    for sl, _w in _BLOCKS:
        s = m[sl].sum()
        if s > 0:
            m[sl] /= s
    return m


def _hellinger(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(max(0.0, 1.0 - np.sqrt(p * q).sum())))


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Weighted Hellinger distance in [0, 1]; 0 = identical outfits."""
    return sum(w * _hellinger(a[sl], b[sl]) for sl, w in _BLOCKS)


def distance_matrix(m: np.ndarray) -> np.ndarray:
    """Pairwise distance() for rows of m; rows with NaN (no descriptor)
    get +inf against everything."""
    s = np.sqrt(np.nan_to_num(m, nan=0.0))
    d = np.zeros((len(m), len(m)))
    for sl, w in _BLOCKS:
        bc = np.clip(1.0 - s[:, sl] @ s[:, sl].T, 0.0, None)
        d += w * np.sqrt(bc)
    bad = np.isnan(m).any(axis=1)
    d[bad, :] = np.inf
    d[:, bad] = np.inf
    return d
