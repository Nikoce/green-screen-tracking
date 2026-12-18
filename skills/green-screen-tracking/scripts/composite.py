"""Project a BGR image into a tracked, green, four-sided display."""
import math

import cv2 as cv
import numpy as np


_UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
_BLACK = (17, 14, 13)


def _layout(quad, image_size, fit, screen_aspect, inset):
    q = np.ascontiguousarray(quad, dtype=np.float32)
    if (q.shape != (4, 2) or not np.isfinite(q).all()
            or not cv.isContourConvex(q) or cv.contourArea(q, oriented=True) < 1):
        raise ValueError("Expected convex display corners ordered TL, TR, BR, BL")
    if not 0 <= inset < 0.5 or min(image_size) <= 0:
        raise ValueError("Expected positive image dimensions and 0 <= inset < 0.5")
    if screen_aspect is None:
        sides = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
        screen_aspect = float((sides[0] + sides[2]) / (sides[1] + sides[3]))
    if not math.isfinite(screen_aspect) or screen_aspect <= 0:
        raise ValueError("screen_aspect must be positive and finite")
    ratio = image_size[0] / image_size[1] / screen_aspect
    if fit == "stretch":
        factor = (1, 1)
    elif fit in ("contain", "cover"):
        bound = min if fit == "contain" else max
        factor = (bound(1, ratio), bound(1, 1 / ratio))
    else:
        raise ValueError("fit must be contain, cover or stretch")
    span = np.float32(factor) * (1 - 2 * inset)
    return q, span


def image_quad(quad, image_size, fit="contain", screen_aspect=None, inset=0.008):
    """Full insert bounds before clipping, in source frame coordinates."""
    if quad is None:
        return None
    q, span = _layout(quad, image_size, fit, screen_aspect, inset)
    plane = (_UNIT - 0.5) * span + 0.5
    return cv.perspectiveTransform(plane[None], cv.getPerspectiveTransform(_UNIT, q))[0]


def _texture(insert, screen, span, inset):
    # Crop before filtering. In cover mode even a panorama needs only the
    # visible slice, and the part beyond a perspective vanishing line is unused.
    dims = np.float32(insert.shape[1::-1])
    visible = np.minimum(span, 1 - 2 * inset)
    src = ((_UNIT - 0.5) * (visible / span) + 0.5) * dims
    lo = np.maximum(0, np.floor(src[0])).astype(int)
    hi = np.minimum(dims, np.ceil(src[2])).astype(int)
    tex = insert[lo[1]:hi[1], lo[0]:hi[0]]
    plane = (_UNIT - 0.5) * visible + 0.5
    dst = cv.perspectiveTransform(plane[None], cv.getPerspectiveTransform(_UNIT, screen))[0]
    sides = np.linalg.norm(np.roll(dst, -1, axis=0) - dst, axis=1)
    target = np.ceil(1.12 * np.maximum(sides[:2], sides[2:]))
    size = np.maximum(1, np.minimum(hi - lo, target)).astype(int)
    if tuple(size) != tex.shape[1::-1]:
        tex = cv.resize(tex, tuple(size), interpolation=cv.INTER_AREA)
    # Gentle detail compensation after antialiasing small projected screens.
    tex = cv.addWeighted(tex, 1.15, cv.GaussianBlur(tex, (5, 5), 0.85), -0.15, 0)
    src = np.float32((src - lo) * (size / (hi - lo)) - 0.5)
    return tex, cv.getPerspectiveTransform(src, dst)


def _ramp(value, start, end):
    return np.clip((value - start) / (end - start), 0, 1)


def _matte(roi, corners, exposure):
    """Return additive foreground correction and insert weight, at plate scale."""
    yy, xx = np.ogrid[:roi.shape[0], :roi.shape[1]]
    xx, yy = xx.astype(np.float32), yy.astype(np.float32)
    dist = np.full(roi.shape[:2], np.inf, np.float32)
    for p, v in zip(corners, np.roll(corners, -1, axis=0) - corners):
        d = ((yy - p[1]) * v[0] - (xx - p[0]) * v[1]) / np.linalg.norm(v)
        np.minimum(dist, d, out=dist)
    b, g, r = cv.split(roi.astype(np.float32) / exposure)
    dominance = g - np.maximum(r, b)
    if not np.any((dist >= -1) & (dominance > 17)):
        return None
    chroma = g - (b + r) * 0.5
    # Estimate the local clean screen from strongly green pixels. An opaque
    # obstruction has no chroma support, even if its quad was interpolated.
    seed = _ramp(dominance, 32, 68) * _ramp(dist, 0, 5)
    kernel = (35, 35)
    weights = cv.boxFilter(seed, -1, kernel) + 0.008

    def estimate(channel, fallback):
        return (cv.boxFilter(seed * channel, -1, kernel) + 0.008 * fallback) / weights

    rb, bb = estimate(r, 40), estimate(b, 40)
    key = np.clip(estimate(chroma, 100), 48, 255)
    # At a blurred warm edge, red can remain stronger than green even after
    # receiving some transmitted light. Restrict this recovery to a small
    # neighbourhood of confirmed screen pixels, excluding dark blue clothing.
    support = cv.dilate(_ramp(dominance, 17, 40) * _ramp(dist, -1, 1),
                        np.ones((19, 19), np.uint8))
    soft = _ramp(dominance, -17, 4) * _ramp(chroma, 2, 10) * support
    a = _ramp(chroma + 0.16 * np.maximum(r - b - 19, 0), 5, key * 0.91)
    a = np.maximum(a, _ramp(dominance, 34, 64) * _ramp(dist, 0, 3))
    a *= _ramp(dist, -1.8, 0)
    a = cv.GaussianBlur(a, (3, 3), 0.47) * soft

    # Estimate premultiplied foreground by subtracting transmitted screen
    # light, then remove residual green from the transition on hair and edges.
    fg = 1 - a
    rr, bb_fg = r - rb * a, b - bb * a
    gg = g - (0.5 * (bb + rb) + key) * a
    neutral = 0.5 * (rr + bb_fg)
    spill = _ramp(dist, -4, -1) * soft
    gg += spill * (np.clip(gg, neutral - 6 * fg, neutral + fg) - gg)
    # Work with differences so non-green pixels and off-panel areas remain
    # identical to the resized source, including when exposure is near zero.
    glow = np.clip((rb + bb) * 0.05 + 2, 3, 11)
    gain = a * exposure
    change = []
    for foreground, original in ((bb_fg, b), (gg, g), (rr, r)):
        delta = (np.clip(foreground, 0, 255 * fg) - original) * exposure + glow * gain
        change.append(np.where((a > 0) | (spill > 0), delta, 0))
    return cv.merge([*change, gain * 0.975])


def composite(frame, insert, quad, exposure, size, fit="contain", screen_aspect=None,
              inset=0.008):
    """Return a uint8 BGR frame. All sizes are (width, height), corners in source px."""
    ow, oh = map(int, size)
    h, w = frame.shape[:2]
    if ow <= 0 or oh <= 0 or not math.isfinite(exposure) or not 0 <= exposure <= 1:
        raise ValueError("Expected positive output dimensions and 0 <= exposure <= 1")
    interp = cv.INTER_AREA if ow < w and oh < h else cv.INTER_CUBIC
    out = cv.resize(frame, (ow, oh), interpolation=interp)
    if quad is None or exposure < 1 / 255:
        return out
    q, span = _layout(quad, insert.shape[1::-1], fit, screen_aspect, inset)
    sx, sy = ow / w, oh / h
    screen = (q + 0.5) * np.float32([sx, sy]) - 0.5
    pad = np.array([sx, sy]) * 6
    x0, y0 = np.maximum(0, np.floor(screen.min(0) - pad)).astype(int)
    x1, y1 = np.minimum([ow, oh], np.ceil(screen.max(0) + pad + 1)).astype(int)
    if x1 <= x0 or y1 <= y0:
        return out
    tex, warp = _texture(insert, screen, span, inset)
    # Tile both grids with a halo larger than the matte's blur radius. Keep
    # the artwork at output resolution rather than enlarging a flat composite.
    tw, th = [max(1, int(640 * min(1, scale))) for scale in (sx, sy)]
    for y in range(y0, y1, th):
        for x in range(x0, x1, tw):
            tile = out[y:min(y1, y + th), x:min(x1, x + tw)]
            box = tile.shape[1::-1]
            left, top = max(0, int(x / sx) - 22), max(0, int(y / sy) - 22)
            right = min(w, math.ceil((x + box[0]) / sx) + 22)
            bottom = min(h, math.ceil((y + box[1]) / sy) + 22)
            local = q - np.float32([left, top])
            correction = _matte(frame[top:bottom, left:right], local, np.float32(exposure))
            if correction is None:
                continue
            lookup = np.array([[1 / sx, 0, (x + 0.5) / sx - 0.5 - left],
                               [0, 1 / sy, (y + 0.5) / sy - 0.5 - top]])
            blend = cv.warpAffine(correction, lookup, box, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                                  borderMode=cv.BORDER_REPLICATE)
            transform = warp.copy()
            transform[:2] -= np.array([[x], [y]]) * warp[2]
            art = cv.warpPerspective(tex, transform, box, flags=cv.INTER_CUBIC,
                                     borderMode=cv.BORDER_CONSTANT, borderValue=_BLACK)
            result = tile + blend[:, :, :3] + art * blend[:, :, 3:4]
            tile[:] = np.clip(result + 0.5, 0, 255).astype(np.uint8)
    return out
