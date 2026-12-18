"""Compare encoded frames with render-time samples and create review images."""
import json
import subprocess as sp
from fractions import Fraction

import cv2 as cv
import numpy as np

from media import BASE, LOCAL, decoded, probe


def save_json(path, obj):
    with path.open('x', encoding='utf-8') as file:
        json.dump(obj, file, ensure_ascii=False, indent=2, allow_nan=False)


def save_image(path, data):
    params = [cv.IMWRITE_JPEG_QUALITY, 95] if path.suffix.lower() == ".jpg" else []
    ok, encoded = cv.imencode(path.suffix, data, params)
    if not ok:
        raise RuntimeError('Cannot encode review image')
    with path.open('xb') as file:
        file.write(encoded.tobytes())


def ranges(indices):
    blocks = []
    for i in indices:
        if blocks and i == blocks[-1][1]+1:
            blocks[-1][1] = i
        else:
            blocks.append([i, i])
    return blocks


def samples(rows):
    n = len(rows)
    points = set(np.linspace(0, n-1, min(n, 12)).round().astype(int))
    for blocks in [ranges(i for i,r in enumerate(rows) if r['status']==tag)
                   for tag in ('missing','interpolated','anchor')] + [
                   ranges(i for i,r in enumerate(rows) if r['exposure'] < .6)]:
        for lo, hi in sorted(blocks, key=lambda b: b[0]-b[1])[:3]:
            points.update([lo, (lo+hi)//2, hi])
    return points


def tile(frame, i, status, quad=None):
    h, w = frame.shape[:2]
    z = min(324/w, 360/h)
    img = cv.resize(frame, None, fx=z, fy=z, interpolation=cv.INTER_AREA)
    if quad is not None:
        cv.polylines(img, [np.rint(np.float32(quad)*z).astype('int32')], True, (40,180,255), 2, cv.LINE_AA)
    return cv.putText(cv.copyMakeBorder(img,0,24,0,0,cv.BORDER_CONSTANT), f'{i}  {status}',
                      (3,len(img)+17), cv.FONT_HERSHEY_SIMPLEX, .45,(250,245,240),1,cv.LINE_AA)


def sheet(tiles, path):
    cols = min(4, len(tiles))
    tiles += [np.zeros_like(tiles[0]) for _ in range(-len(tiles) % cols)]
    save_image(path, np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]))


def fingerprint(frame, q):
    if q is None:
        stamp = cv.resize(frame, (96,54), interpolation=cv.INTER_AREA)
    else:
        target = np.float32([[0,0],[191,0],[191,107],[0,107]])
        warp = cv.getPerspectiveTransform(np.float32(q), target)
        stamp = cv.warpPerspective(frame, warp, (192,108))
        stamp = cv.resize(stamp, (96,54), interpolation=cv.INTER_AREA)
    return cv.cvtColor(stamp, cv.COLOR_BGR2GRAY)


def green_rim(frame, q):
    """Screen edge spot check. Green art or background can produce false positives."""
    if q is None:
        return 0
    p = np.float32(q)
    v = np.roll(p, -1, axis=0)-p
    normal = np.stack((v[:,1],-v[:,0]),axis=1)/np.linalg.norm(v,axis=1)[:,None]
    uv = np.linspace(.01,.99,128,dtype=np.float32)[None,:,None]
    samples = p[:,None] + uv*v[:,None] + .55*normal[:,None]
    b,g,r = cv.split(cv.remap(frame, samples, None, cv.INTER_LINEAR).astype(np.int16))
    return int(((g-np.maximum(b,r))>42).sum())


def check(path, src, size, mute, rows, expected, dest):
    info = probe(path)
    n = len(rows)
    rate = Fraction(src['fps'])
    if (info['width'],info['height']) != size or Fraction(info['fps']) != rate:
        raise RuntimeError('Output geometry or frame rate mismatch')
    if abs(info['duration'] - n/float(rate)) > 0.5/float(rate)+.001:
        raise RuntimeError('Unexpected presentation duration')
    if len(info['audio']) != (0 if mute else len(src['audio'])):
        raise RuntimeError('Audio stream count mismatch')
    if info['audio']:
        sp.run([*BASE,*LOCAL,'-i',str(path),'-map','0:a','-f','null','-'], check=True)
    points = samples(rows)
    tiles, errors, rim = [], [], []
    with decoded(info) as video:
        for i, frame in enumerate(video):
            if i >= n:
                raise RuntimeError('Output has extra frames')
            if i in points:
                tiles.append(tile(frame, i, rows[i]['status']))
            q, target = expected[i]
            rim.append(green_rim(frame, q))
            errors.append(float(cv.absdiff(fingerprint(frame, q), target).mean()))
    if len(errors) != n:
        raise RuntimeError('Output is missing frames')
    if max(errors) > 14:
        raise RuntimeError(f'Encoded picture differs at frame {np.argmax(errors)}')
    sheet(tiles, dest['sheet'])
    save_image(dest['last'], frame)
    flagged = ranges(i for i,hits in enumerate(rim) if hits >= 5)
    if flagged:
        print('Check possible green edges at:', flagged[:20], flush=True)
    return dict(size=list(size), fps=str(rate), frames=n, duration=info['duration'],
                audio_codecs=info['audio'], source_audio_codecs=src['audio'],
                green_rim_review=flagged, max_green_rim_samples_of_512=max(rim),
                samples=sorted(int(p) for p in points),
                max_encoded_luma_mae=round(max(errors),3),
                last_screen_width=round(float(np.linalg.norm(expected[-1][0][1]-expected[-1][0][0])),1)
                                  if expected[-1][0] is not None else None)
