"""Sparse rebuild of a drawing from a fixed visual vocabulary (the idea of Hicham Janati, tested here on drawings).

    image ~ overlay( f_1(x_1), ..., f_n(x_n) ),  x_i = a token of the vocabulary,
                                                  f_i = turn / mirror / scale / contrast and a position, few tokens.

The vocabulary of one labelled sheet:
  symbol tokens   one stamp per symbol type, cut from one example box. Ink only: "contrast" is removed by keeping
                  one fact per pixel, ink (darker than the sheet's median grey minus DELTA) or not.
                  Poses: 4 quarter turns x mirror (duplicates of symmetric stamps dropped); scales from SCALES.
                  Stamps are CLEANED: ink of the labelled sheet that the line tokens explain (a wall or wire crossing
                  the example box) is removed from the stamp, so the stamp is the symbol, not symbol + wire.
  line tokens     straight runs of ink at least L long at 0 / 45 / 90 / 135 degrees (thin, bold or double lines
                  alike), and solid fills wider than any symbol's solid part. L = 1.1 x the largest example side
                  (at least 40 px).
Matching tolerance: a stamp pixel counts as present when image ink lies within r px of it.
Sparse pursuit (greedy "matching pursuit" with overlay):
  candidates   every local best position of every stamp whose ink is present at >= TAU_MIN ("fit")
  gain         new - alpha * missing; new = residual ink pixels the stamp would explain (within r of its ink),
               missing = stamp ink with no image ink near it
  loop         place the candidate with the highest gain, remove the ink it explains from the residual, repeat;
               a token is placed only if new >= rho * (its own ink) and gain > 0. rho is the sparsity price: a token
               must pay for itself with enough new ink. Overlapping tokens never explain the same ink twice, so a
               second copy, or a look-alike contained in an already placed symbol, has nothing left to explain.
  with line tokens the residual starts as ink minus what the line tokens explain (walls, wires, pipes, fills).
Output per placed symbol token: its stamp's box at the placed position and score = (fit - TAU_MIN) / (1 - TAU_MIN).
Does not check: accuracy (eval/ scores it against an answer key).
"""

import heapq

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
DELTA = 25            # ink = darker than the sheet's median grey minus this (some sheets have a grey background)
TAU_MIN = 0.6         # lowest fit a candidate may have
SCALES = (0.8, 1.0, 1.25)
CELL = 3              # plateau thinning: at most one candidate per CELL x CELL cell and stamp
CAP = 6000            # at most this many candidates per stamp (best fit first)
MIN_INK = 15          # a stamp with less ink than this (after cleaning) is not used


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"))


def ink_of(gray, median=None):
    """1 where the pixel is ink. median: the background grey to compare with (default: this image's median)."""
    m = float(np.median(gray)) if median is None else float(median)
    return (gray < m - DELTA).astype(np.uint8)


def unit_sizes(examples, label_ink):
    """L (line length) and k (fill square) for a labelled sheet, from its example boxes."""
    side, rad = 0, 0.0
    for b in examples:
        x0, y0, x1, y1 = int(np.floor(b[0])), int(np.floor(b[1])), int(np.ceil(b[2])), int(np.ceil(b[3]))
        side = max(side, x1 - x0, y1 - y0)
        crop = label_ink[max(y0, 0):y1, max(x0, 0):x1]
        if crop.size and crop.any():
            dt = cv2.distanceTransform(np.pad(crop, 1), cv2.DIST_L2, 3)
            rad = max(rad, float(dt.max()))
    return max(40, int(round(1.1 * side))), max(9, int(2.2 * rad) + 1)


def geometry(ink, L, k):
    """Pixels explained by the line tokens: straight runs >= L at 0/45/90/135 degrees, and solid fills >= k x k."""
    m = np.zeros_like(ink)
    for ker in (np.ones((1, L), np.uint8), np.ones((L, 1), np.uint8), np.eye(L, dtype=np.uint8),
                np.ascontiguousarray(np.fliplr(np.eye(L, dtype=np.uint8)))):
        m |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, ker)
    m |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    return m


def make_stamps(label_ink, label_geom, classes, r, scales=SCALES):
    """classes: [(cls, example box)]. -> list of stamps (dict), list of (cls, why) left out."""
    stamps, left = [], []
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    for t, (cls, b) in enumerate(classes):
        x0, y0, x1, y1 = int(np.floor(b[0])), int(np.floor(b[1])), int(np.ceil(b[2])), int(np.ceil(b[3]))
        x0, y0 = max(x0, 0), max(y0, 0)
        crop = (label_ink[y0:y1, x0:x1] & (1 - label_geom[y0:y1, x0:x1])).astype(np.float32)
        if crop.size == 0 or crop.sum() < MIN_INK:
            left.append((cls, "too little ink after cleaning"))
            continue
        made = 0
        for sc in scales:
            if sc == 1.0:
                m = crop > 0.5
            else:
                w, h = max(3, int(round(crop.shape[1] * sc))), max(3, int(round(crop.shape[0] * sc)))
                m = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR) > 0.35
            seen = set()
            for flip in (False, True):
                a = m[:, ::-1] if flip else m
                for rot in range(4):
                    s = np.ascontiguousarray(np.rot90(a, rot)).astype(np.uint8)
                    key = (s.shape, s.tobytes())
                    if key in seen or s.sum() < MIN_INK:
                        continue
                    seen.add(key)
                    sd = cv2.dilate(np.pad(s, r), ker)
                    stamps.append({"t": t, "cls": cls, "rot": rot, "flip": flip, "scale": sc, "S": s, "Sd": sd,
                                   "n": int(s.sum()), "h": s.shape[0], "w": s.shape[1]})
                    made += 1
        if not made:
            left.append((cls, "no usable pose"))
    return stamps, left


def candidates(D, stamps, tau=TAU_MIN):
    """Local best positions of every stamp with fit >= tau. D = image ink dilated by r (uint8).
    -> arrays (stamp index, x, y, fit), float32 fit."""
    Df = D.astype(np.float32)
    H, W = D.shape
    si, xs, ys, fs = [], [], [], []
    for i, st in enumerate(stamps):
        if st["h"] > H or st["w"] > W:
            continue
        F = cv2.matchTemplate(Df, st["S"].astype(np.float32), cv2.TM_CCORR) / st["n"]
        mx = cv2.dilate(F, np.ones((5, 5), np.uint8))
        yy, xx = np.nonzero((F >= tau) & (F >= mx - 1e-4))
        if not len(yy):
            continue
        f = F[yy, xx]
        o = np.lexsort((xx, yy, -f))                                   # best first
        yy, xx, f = yy[o], xx[o], f[o]
        _, first = np.unique((yy // CELL) * (W // CELL + 1) + xx // CELL, return_index=True)
        first = np.sort(first)[:CAP]
        si.append(np.full(len(first), i, np.int32))
        xs.append(xx[first].astype(np.int32))
        ys.append(yy[first].astype(np.int32))
        fs.append(np.minimum(f[first], 1.0).astype(np.float32))
    if not si:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    return np.concatenate(si), np.concatenate(xs), np.concatenate(ys), np.concatenate(fs)


def _window(R, st, x, y, r):
    """Residual window under the stamp's dilated mask (clipped at the sheet edge) and the matching mask."""
    H, W = R.shape
    ya, xa = y - r, x - r
    yb, xb = ya + st["Sd"].shape[0], xa + st["Sd"].shape[1]
    cy0, cx0 = max(ya, 0), max(xa, 0)
    cy1, cx1 = min(yb, H), min(xb, W)
    return (slice(cy0, cy1), slice(cx0, cx1)), st["Sd"][cy0 - ya:cy1 - ya, cx0 - xa:cx1 - xa]


def pursue(R, cand, stamps, r, alpha, rho, on_place=None):
    """Greedy sparse pursuit with overlay. R = residual ink (uint8, modified in place).
    on_place(i, new, gain): optional, called after each placement (the figures use it to log the steps).
    -> list of placed candidate indices, in the order placed."""
    si, xs, ys, fs = cand
    heap = []
    for i in range(len(si)):
        st = stamps[si[i]]
        win, sd = _window(R, st, xs[i], ys[i], r)
        new = int((R[win] & sd).sum())
        g = new - alpha * (1.0 - fs[i]) * st["n"]
        if new >= rho * st["n"] and g > 0:
            heap.append((-g, i))
    heapq.heapify(heap)
    placed = []
    while heap:
        _, i = heapq.heappop(heap)
        st = stamps[si[i]]
        win, sd = _window(R, st, xs[i], ys[i], r)
        new = int((R[win] & sd).sum())
        g = new - alpha * (1.0 - fs[i]) * st["n"]
        if new < rho * st["n"] or g <= 0:
            continue                                                   # can only get worse: drop for good
        if heap and g < -heap[0][0] - 1e-9:
            heapq.heappush(heap, (-g, i))                              # lazy greedy: re-queue with its true gain
            continue
        R[win] &= (1 - sd).astype(np.uint8)
        placed.append(i)
        if on_place is not None:
            on_place(i, new, g)
    return placed


def boxes_of(idx, cand, stamps):
    """-> {cls: [[x0, y0, x1, y1, score]]} for the candidate indices."""
    si, xs, ys, fs = cand
    out = {}
    for i in idx:
        st = stamps[si[i]]
        sc = round(float((fs[i] - TAU_MIN) / (1 - TAU_MIN)), 4)
        out.setdefault(st["cls"], []).append([int(xs[i]), int(ys[i]), int(xs[i] + st["w"]), int(ys[i] + st["h"]), sc])
    return out


def nms_by_type(cand, stamps, iou=0.5):
    """Template matching with no sparsity: every candidate, one box per spot within each type (best fit first)."""
    si, xs, ys, fs = cand
    keep = []
    by_t = {}
    for i in np.argsort(-fs, kind="stable"):
        by_t.setdefault(stamps[si[i]]["cls"], []).append(i)
    for cls, idx in by_t.items():
        grid = {}
        G = 64
        for i in idx:
            st = stamps[si[i]]
            b = (xs[i], ys[i], xs[i] + st["w"], ys[i] + st["h"])
            cells = [(cx, cy) for cx in range(b[0] // G, b[2] // G + 1) for cy in range(b[1] // G, b[3] // G + 1)]
            clash = False
            for c in cells:
                for o in grid.get(c, ()):
                    w = min(b[2], o[2]) - max(b[0], o[0])
                    h = min(b[3], o[3]) - max(b[1], o[1])
                    if w > 0 and h > 0:
                        inter = w * h
                        if inter / ((b[2] - b[0]) * (b[3] - b[1]) + (o[2] - o[0]) * (o[3] - o[1]) - inter) >= iou:
                            clash = True
                            break
                if clash:
                    break
            if not clash:
                keep.append(i)
                for c in cells:
                    grid.setdefault(c, []).append(b)
    return keep
