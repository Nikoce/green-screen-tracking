"""Track a single predominantly green rectangular display. Coordinates are full-frame pixels."""
import math

import cv2 as cv
import numpy as np


def _lengths(p):
    return np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)


def _polygon(p):
    return (p.shape == (4, 2) and np.isfinite(p).all()
            and cv.isContourConvex(p) and cv.contourArea(p, oriented=True) > 0)


def _candidates(frame, roi, level, prior):
    x, y, w, h = roi
    image = frame[y:y+h, x:x+w]
    scale = min(1., 1400 / max(w, h))
    if scale < 1:
        image = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    b, g, r = cv.split(image)
    excess = cv.subtract(g, cv.max(b, r))
    mask = cv.threshold(excess, max(5, round(37 * level)), 255, cv.THRESH_BINARY)[1]
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    minimum = max(120, mask.size * .0008)
    options = []
    for c in sorted(contours, key=cv.contourArea, reverse=True)[:12]:
        area = cv.contourArea(c)
        if area < minimum:
            break
        hull = cv.convexHull(c)
        cover = area / cv.contourArea(hull)
        if cover < .74:
            continue
        perimeter = cv.arcLength(hull, True)
        for tol in (.004, .008, .013, .02, .03, .04):
            p = cv.approxPolyDP(hull, tol * perimeter, True).reshape(-1, 2)
            if len(p) <= 4:
                break
        if len(p) != 4 or cv.contourArea(p) < cv.contourArea(hull) * .82:
            continue
        p = (p.astype(np.float32) + .5) / scale - .5 + np.float32([x, y])
        sides = _lengths(p)
        if min(sides) < 15 or max(sides) > 6 * min(sides):
            continue
        # Start at the corner followed by the most rightward-oriented edge.
        rotation = ((np.roll(p, -1, axis=0) - p)[:, 0] / sides).argmax()
        rank = area * cover**2
        if prior is not None:
            distances = [np.linalg.norm(np.roll(p, -k, axis=0) - prior) for k in range(4)]
            rotation = np.argmin(distances)
            d = min(distances) / _lengths(prior).mean()
            rank /= (1 + 4*d*d)**2
        options.append((rank, np.roll(p, -rotation, axis=0)))
    return [p for _, p in sorted(options, reverse=True, key=lambda item: item[0])[:3]]


def _edge(frame, a, b, level, radius, regularize):
    """Sample strips normal to one edge. Fit the subpixel transition with robust weights."""
    length = np.linalg.norm(b - a)
    tangent = (b - a) / length
    normal = np.float32([-tangent[1], tangent[0]])
    t = np.linspace(.045, .955, min(480, max(16, int(length))), dtype=np.float32)
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    xy = a + t[:, None, None] * (b - a) + normal * x[:, None]
    blue, green, red = cv.split(cv.remap(frame, xy, None, cv.INTER_LINEAR,
                                        borderMode=cv.BORDER_REPLICATE).astype(np.float32))
    key = green - (blue + red) * .5
    # Prefer the luminance rise at a dark bezel. Chroma handles a white frame.
    dark = (green[:, :-8] < .58 * green[:, 8:]) & (
        np.maximum(red[:, :-8], blue[:, :-8]) < green[:, 8:] * .78)
    pale = np.minimum(red[:, :-8], blue[:, :-8]) > green[:, 8:] * .5
    rising = (green[:, 5:-3] - green[:, 3:-5]) * .78 + (key[:, 6:-2] - key[:, 2:-6]) * .22
    grad = np.where(dark, rising, key[:, 5:-3] - key[:, 3:-5])
    valid = (key[:, 8:] > 27*level) & (key[:, :-8] < .48*key[:, 8:])
    bezel = dark if (valid & dark).any(1).mean() > .15 else pale
    score = grad * valid * bezel * np.exp(-.5 * (x[4:-4] / (radius * .55))**2)
    rows = np.arange(len(t))
    k = score.argmax(1) + 4
    good = score.max(1) > 14 * level
    j = k[:, None] + np.arange(-3, 4)
    signal = np.where(dark[rows, k-4, None], green, key)
    weight = np.maximum(0., signal[rows[:, None], j+1] - signal[rows[:, None], j-1])
    weight *= np.exp(-.5 * (np.arange(-3, 4) / 2.4)**2)
    loc = (weight * x[j]).sum(1) / (weight.sum(1) + .0001)
    design = np.stack((1-t, t), axis=1)
    offset = np.zeros(2)
    for sigma in (7., 3., 1.5, 1., .72):
        wt = good / (1 + ((loc - design @ offset) / sigma)**2)
        d = design.T * wt
        offset = np.linalg.solve(d @ design + np.eye(2)*regularize, d @ loc)
    ratio = (good & (np.abs(loc - design @ offset) < 1.6)).mean()
    if ratio < .1:
        offset[:] = 0
    start, end = a + offset[0]*normal, b + offset[1]*normal
    return np.cross([*start, 1.], [*end, 1.]) / length, ratio


def _refine(frame, poly, level, partial=False):
    radius = round(np.clip(min(_lengths(poly)) * .12, 8, 32))
    lines, ratios = zip(*[_edge(frame, a, b, level, radius, 2. if partial else .008)
                          for a, b in zip(poly, np.roll(poly, -1, axis=0))])
    points = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.min(np.abs(points[:, 2])) < .35:
        return poly, 0.
    q = (points[:, :2] / points[:, 2:]).astype(np.float32)
    if not _polygon(q) or np.max(np.abs(q - poly)) > radius * 1.6:
        return poly, 0.
    return q, min(ratios)


def _consistent(q, prior, gap):
    if prior is None:
        return True
    before = _lengths(prior)
    side = before.mean()
    # A foreground edge traversing the screen abruptly changes only one dimension.
    change = np.log(_lengths(q) / before)
    distortion = abs(change[::2].mean() - change[1::2].mean())
    diff = q - prior
    shift = diff.mean(0)
    deformation = np.linalg.norm(diff - shift, axis=1).max() / side
    return (np.linalg.norm(shift) < side * min(.8, .27 + gap*.09)
            and deformation < min(.115, .044 + gap*.005)
            and distortion < min(.047, .032 + gap*.002))


def _crop(frame, p):
    # Only a bounded, downscaled neighborhood is kept while both ends of a gap are unknown.
    pad = int(.25 * _lengths(p).mean()) + 8
    x, y = np.maximum(0, p.min(0).astype(int) - pad)
    u, v = p.max(0).astype(int) + pad
    image = frame[y:v, x:u]
    scale = min(1., 512 / max(image.shape))
    if scale < 1:
        image = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    return image.copy(), np.float32([x, y]), scale


def _smooth(poses, start, stop, anchors):
    """Bound temporal corrections to keep accelerating screens registered."""
    if stop-start < 3:
        return
    a = np.stack(poses[start:stop])
    pos = a.mean(1, keepdims=True)
    def smooth(data, sigma, bound):
        filt = cv.GaussianBlur(data.reshape(len(data), -1), (1, 7), sigma,
                               borderType=cv.BORDER_REPLICATE).reshape(data.shape)
        return data + np.clip(filt - data, -bound, bound)
    filtered = smooth(pos, .65, .23) + smooth(a-pos, 1.18, .58)
    for i in range(start, stop):
        if i not in anchors:
            poses[i] = filtered[i-start]


def track(frames, fps, roi=None, anchors=None, max_gap=None):
    """Return one JSON record per BGR frame. Never extrapolate before/after the track."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    limit = max(1, round(fps)) if max_gap is None else max_gap
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("max_gap must be a nonnegative number of frames")
    anchors = {i: np.ascontiguousarray(p, dtype=np.float32) for i, p in (anchors or {}).items()}
    poses, states, brightness, highlights = [], [], [], []
    last = None
    pending = {}
    cuts = set()
    for i, frame in enumerate(frames):
        if i == 0:
            h, w = frame.shape[:2]
            roi = (0, 0, w, h) if roi is None else tuple(roi)
            x, y, rw, rh = roi
            if x < 0 or y < 0 or rw <= 0 or rh <= 0 or x+rw > w or y+rh > h:
                raise ValueError("ROI must be inside the input frame")
            for n, p in anchors.items():
                if n < 0 or not _polygon(p) or (p < 0).any() or (p > [w, h]).any():
                    raise ValueError(f"Invalid anchor at frame {n}; use clockwise TL TR BR BL")
        if frame.shape != (h, w, 3) or frame.dtype != np.uint8:
            raise ValueError("Expected fixed-size 8-bit BGR frames")
        thumbnail = frame[::8, ::8]
        light = float(thumbnail.mean())
        brightness.append(light)
        highlights.append(float(np.percentile(thumbnail, 99.9)))
        level = min(1., max(.055, light / 112.))
        gap = i-last-1 if last is not None else limit+1
        prior = poses[last] if gap <= limit else None
        q = anchors.get(i)
        if q is None:
            candidates = _candidates(frame, roi, level, prior)
            if prior is not None and gap < 3:
                candidates.insert(0, prior)
            reacquire = None
            for p in candidates:
                estimate, quality = _refine(frame, p, level)
                if quality >= .32 and _consistent(estimate, prior, gap):
                    q = estimate
                    break
                # A hard cut can move the entire panel well outside the previous position.
                if prior is not None and quality >= .52 and reacquire is None:
                    delta = estimate.mean(0) - prior.mean(0)
                    side_change = np.max(np.abs(np.log(_lengths(estimate) / _lengths(prior))))
                    if side_change < .08 and np.linalg.norm(delta) > .55 * _lengths(prior).mean():
                        reacquire = estimate
            if q is None and reacquire is not None:
                q, prior = reacquire, None
                cuts.add(i)
        poses.append(q)
        states.append('missing' if q is None else 'anchor' if i in anchors else 'detected')
        if q is None:
            if prior is not None and gap < limit and len(pending) < 90:
                pending[i] = _crop(frame, prior)
            continue
        if prior is not None and gap and (_consistent(q, prior, gap)
                                         or (last in anchors and i in anchors)):
            for j in range(last+1, i):
                fraction = (j-last)/(i-last)
                pred = prior + (q-prior)*fraction
                if not _polygon(pred):
                    continue
                if j in pending:
                    img, origin, scale = pending[j]
                    fit, _ = _refine(img, (pred-origin)*scale,
                                     min(1., max(.055, brightness[j]/112.)), partial=True)
                    residual = fit/scale + origin - pred
                    pred += np.clip(residual, -5., 5.)
                poses[j], states[j] = pred, 'interpolated'
        pending.clear()
        last = i
    if any(i >= len(poses) for i in anchors):
        raise ValueError("Anchor lies beyond the input video")
    if last is None:
        raise ValueError("No reliable green display found. Check the ROI or provide keyframes.")
    start = 0
    for i in range(len(poses)+1):
        if i in cuts or i == len(poses) or poses[i] is None:
            _smooth(poses, start, i, anchors)
            start = i if i in cuts else i+1
    # Match short dips to black; leave sustained levels and ordinary lighting variations alone.
    window = max(2, round(fps*.65))
    result = []
    for i, p in enumerate(poses):
        span = slice(max(0, i-window), i+window+1)
        neighborhood = highlights[span]
        peak = max(neighborhood)
        ratio = highlights[i] / max(peak, .01)
        average = brightness[i] / max(max(brightness[span]), .01)
        # An occluder can change the mean sharply without a matching shift in highlights.
        fade = min(neighborhood) < peak*.55 and abs(ratio-average) < .16
        exposure = max(.01, (ratio+average)/2) if fade and ratio < .95 else 1.
        result.append(dict(frame=i, quad=None if p is None else np.round(p.astype(float), 4).tolist(),
                           status=states[i], exposure=round(exposure, 5)))
    return result
