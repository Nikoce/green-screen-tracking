"""Track one green device display once, then composite one or more inserts locally."""
import argparse
from collections import Counter
from contextlib import closing
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess as sp
import sys
import uuid

sys.dont_write_bytecode = True
try:
    import cv2 as cv
    import numpy as np
except ImportError:
    raise SystemExit('Use the skill Python environment with numpy and opencv-python-headless.')

from composite import composite
from media import decoded, encoder, inserts, probe, STILLS, VIDEO
from review import check, fingerprint, ranges, samples, save_json, sheet, tile
from tracking import track


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True, help='Local plate video')
    p.add_argument('--out', type=Path, required=True, help='Output folder, no overwrite')
    p.add_argument('--insert', type=Path, action='extend', nargs='+', help='Images and/or videos, one render each')
    p.add_argument('--track-only', action='store_true', help='Track, preview, then stop')
    p.add_argument('--track', type=Path, help='Reuse a matching tracking.json from a previous run')
    p.add_argument('--roi', type=int, nargs=4, metavar=('X','Y','W','H'))
    p.add_argument('--anchors', type=Path, help='JSON object keyed by zero-based frames, TL TR BR BL pixel coords')
    p.add_argument('--max-gap', type=int, help='Maximum interpolated gap in frames, default 1 second')
    p.add_argument('--allow-missing', action='store_true', help='Pass untracked frames through unchanged after visual inspection')
    p.add_argument('--screen-aspect', type=aspect, help='Physical display width:height, e.g. 16:10 or 9:16')
    p.add_argument('--fit', choices=['contain','cover','stretch'], default='contain')
    p.add_argument('--inset', type=float, default=.008, help='Fraction at each edge')
    p.add_argument('--insert-end', choices=['hold','loop'], default='hold')
    p.add_argument('--long-edge', type=int, default=0, help='Output long edge in px. Default preserves plate size')
    p.add_argument('--end-zoom', type=float, default=1., help='Optional gentle end push, e.g. 1.14')
    p.add_argument('--zoom-seconds', type=float, default=2.75)
    p.add_argument('--hold-seconds', type=float, default=1.5)
    p.add_argument('--crf', type=int, default=15)
    p.add_argument('--mute', action='store_true', help='Remove plate audio only if requested')
    a = p.parse_args()
    if bool(a.insert) == a.track_only:
        p.error('Choose --insert FILE [FILE ...] or --track-only')
    if a.track and (a.roi or a.anchors or a.max_gap is not None):
        p.error('Use fresh tracking to apply --roi, --anchors or --max-gap')
    if not (0 <= a.inset < .25 and 1 <= a.end_zoom <= 2 and 0 < a.zoom_seconds < 3600
            and 0 <= a.hold_seconds < 3600 and 0 <= a.crf <= 40 and 0 <= a.long_edge <= 8192):
        p.error('Check inset, zoom, duration, CRF and long edge values')
    return a


def aspect(value):
    try:
        n = float(Fraction(value.replace(':','/')))
        if .1 <= n <= 10:
            return n
    except (ValueError, ZeroDivisionError, OverflowError):
        pass
    raise argparse.ArgumentTypeError('Expected a positive screen ratio such as 16:10')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def validate(rows, src):
    if not isinstance(rows, list) or not rows:
        raise ValueError('Missing track data')
    if not src['normalized'] and src['frames'] and len(rows) != src['frames']:
        raise ValueError('Frame count does not match the source')
    for i,r in enumerate(rows):
        if r['frame'] != i or not 0 <= r['exposure'] <= 1:
            raise ValueError(f'Invalid frame index or exposure at {i}')
        if r.get('status') not in {'detected','anchor','interpolated','missing','imported'}:
            raise ValueError(f'Invalid track status at {i}')
        if (r['quad'] is None) != (r['status']=='missing'):
            raise ValueError(f'Invalid missing-frame record at {i}')
        if r['quad'] is None:
            continue
        q = np.float32(r['quad'])
        if (q.shape != (4,2) or not np.isfinite(q).all() or not cv.isContourConvex(q)
            or cv.contourArea(q, oriented=True) < 1 or np.abs(q).max() > 3*max(src['width'],src['height'])):
            raise ValueError(f'Invalid corners at frame {i}')
    if not any(r['quad'] is not None for r in rows):
        raise ValueError('Track contains no usable screen')


def read_track(path, identity):
    obj = load(path)
    if isinstance(obj, list):
        # Older OpenMontage projects kept unbound point lists. Require the sibling
        # single-plate manifest as proof of identity before importing those points.
        manifest = load(path.with_name('asset_manifest.json'))
        plates = [r for r in manifest['assets'] if r['type']=='video']
        if len(plates) != 1 or manifest['metadata']['sha256'][plates[0]['path']] != identity['sha256']:
            raise ValueError('Legacy track has no matching single plate')
        return [dict(r, status='imported') for r in obj]
    if obj.get('schema') != 1 or obj.get('source') != identity:
        raise ValueError('Tracking cache belongs to a different plate or decoding format. Re-track in a new directory.')
    return obj['frames']


def get_track(a, src, identity):
    path = a.track or a.out / 'tracking.json'
    preview = a.out / 'tracking.jpg'
    fresh = not a.track and not path.exists()
    if fresh:
        anchors = {}
        if a.anchors:
            data = load(a.anchors)
            if not isinstance(data,dict):
                raise ValueError('Anchors must be a JSON object')
            anchors = {int(k):np.float32(v) for k,v in data.items()}
        with decoded(src) as frames:
            rows = track(frames, float(Fraction(src['fps'])), a.roi, anchors, a.max_gap)
        validate(rows, src)
        save_json(path,dict(schema=1,source=identity,frames=rows))
    else:
        if a.roi or a.anchors or a.max_gap is not None:
            raise ValueError('Track already exists. Use a fresh --out for changed parameters.')
        rows = read_track(path,identity)
        validate(rows,src)
    print('Tracked' if fresh else 'Reused',path,dict(Counter(r['status'] for r in rows)), flush=True)
    if fresh or (a.track_only and not preview.exists()):
        points, tiles = samples(rows), []
        with decoded(src) as frames:
            for i,frame in enumerate(frames):
                if i in points:
                    tiles.append(tile(frame,i,rows[i]['status'],rows[i]['quad']))
        sheet(tiles,preview)
    missing = ranges(i for i,r in enumerate(rows) if r['quad'] is None)
    if missing:
        print('Inspect untracked frames (inclusive):',missing[:40],file=sys.stderr)
        if not a.track_only and not a.allow_missing:
            raise ValueError('Missing screen positions. Check the preview and refine anchors, or explicitly pass through verified offscreen frames.')
    return rows


def display_ratio(rows):
    candidates = []
    for r in rows:
        if r['quad'] is None or r['status']=='interpolated':
            continue
        p = np.float32(r['quad'])
        sides = np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
        candidates.append((cv.contourArea(p), (sides[0]+sides[2])/(sides[1]+sides[3])))
    ratios = [s for _,s in sorted(candidates,reverse=True)[:max(1,len(candidates)//5)]]
    return float(np.median(ratios))


def outputs(folder, inputs):
    jobs, names = [], set()
    for item in inputs or []:
        if not item.is_file() or item.suffix.lower() not in STILLS | VIDEO:
            raise ValueError(f'Invalid local insert: {item}')
        stem = item.stem
        dest = {key:folder/(stem+suffix) for key,suffix in [
            ('video','.mp4'), ('last','.last.png'), ('sheet','.contact.jpg'), ('qa','.qa.json')]}
        for path in dest.values():
            if path.exists() or str(path).casefold() in names:
                raise FileExistsError(f'Output exists or two inserts share a name: {path}. Use a new folder or unique stems.')
            names.add(str(path).casefold())
        jobs.append((item,dest))
    return jobs


def zooms(rows, a, size, fps):
    n = len(rows)
    duration = min(a.zoom_seconds,n/fps)
    hold = min(a.hold_seconds, max(0.,n/fps-duration))
    t = np.clip((np.arange(n)-(n-1)+(hold+duration)*fps)/(duration*fps), 0, 1)
    curve = t*t*t*(10+t*(6*t-15))
    # Keep the screen inside a safety margin. The bezel varies and needs visual review.
    z = a.end_zoom
    for i in np.flatnonzero(curve > 0):
        if rows[i]['quad'] is None:
            z = 1.
            break
        radius = float(np.max(np.abs((np.float32(rows[i]['quad'])+.5)/size-.5)))
        if radius > 0:
            z = min(z, 1+max(0,.45/radius-1)/float(curve[i]))
    return 1 + curve*(z-1)


def render(a, src, identity, rows, item, dest, ratio):
    w,h = src['width'],src['height']
    factor = a.long_edge/max(w,h) if a.long_edge else 1.
    size = tuple(2*round(d*factor/2) for d in (w,h))
    if min(size)<16 or max(size)>8192:
        raise ValueError('Choose a supported output size')
    zoom = zooms(rows,a,(w,h),float(Fraction(src['fps'])))
    if a.end_zoom > 1 and zoom[-1] < a.end_zoom-.001:
        print(f'Zoom limited to {zoom[-1]:.3f} to keep screen in frame',flush=True)
    final = dest['video']
    temp = final.with_name('.'+final.stem+'-'+uuid.uuid4().hex[:10]+'.partial.mp4')
    print(f'Rendering {final.name} {size} at {src["fps"]} fps',flush=True)
    expected = []
    with closing(inserts(item,src['fps'],a.insert_end=='loop')) as feed, decoded(src) as frames, \
            encoder(temp,src,size,len(rows),a.mute,a.crf) as stream:
        for i,frame in enumerate(frames):
            if i>=len(rows):
                raise ValueError('More plate frames than track entries')
            row = rows[i]
            q = np.float32(row['quad']) if row['quad'] is not None else None
            insert = next(feed)
            out = composite(frame,insert,q,row['exposure'],size,a.fit,ratio,a.inset)
            if q is not None:
                q = (q+.5)*np.float32([size[0]/w,size[1]/h])-.5
            if zoom[i] > 1:
                center = (np.float32(size)-1)*.5
                matrix = cv.getRotationMatrix2D(tuple(center),0,float(zoom[i]))
                out = cv.warpAffine(out,matrix,size,flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
                if q is not None:
                    q = (q-center)*float(zoom[i])+center
            expected.append((q,fingerprint(out,q)))
            stream.write(memoryview(out))
        if len(expected) != len(rows):
            raise ValueError('Fewer plate frames than track entries')
    qa = check(temp,src,size,a.mute,rows,expected,dest)
    qa.update(plate_sha256=identity['sha256'],insert_sha256=sha(item),
              tracking=dict(Counter(r['status'] for r in rows)),
              review_ranges={s:ranges(i for i,r in enumerate(rows) if r['status']==s)
                             for s in ('interpolated','missing')},
              fit=a.fit,screen_aspect=ratio,inset=a.inset,actual_end_zoom=round(float(zoom[-1]),5),
              insert_end=a.insert_end,video=final.name,normalized_fps=src['normalized'])
    if final.exists():
        raise FileExistsError(final)
    temp.rename(final)
    save_json(dest['qa'],qa)
    print('Verified',final,flush=True)


def main():
    a = parse()
    cv.setNumThreads(3)
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise ValueError('Install FFmpeg and ffprobe on PATH first')
    src = probe(a.source)
    identity = dict(sha256=sha(a.source), **{k:src[k] for k in ('width','height','fps','normalized')})
    print('Source',identity['width'],identity['height'],src['fps'],'fps, audio:',src['audio'],flush=True)
    if src['normalized']:
        print('Unequal frame-rate metadata: sampling at the average rate. Check timing.')
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = outputs(a.out,a.insert)
    rows = get_track(a,src,identity)
    if a.track_only:
        return
    ratio = a.screen_aspect or display_ratio(rows)
    print(f'Screen width/height: {ratio:.4f}')
    for item,dest in jobs:
        render(a,src,identity,rows,item,dest,ratio)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError, sp.CalledProcessError, cv.error, KeyError, TypeError) as exc:
        raise SystemExit(f'green-screen-tracking: {exc}') from None
