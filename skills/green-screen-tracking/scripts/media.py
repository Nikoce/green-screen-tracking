"""File-based FFmpeg I/O. RGB plates are always full-range OpenCV BGR."""
import json
import subprocess as sp
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np

STILLS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}
VIDEO = {'.mp4', '.mov', '.mkv', '.m4v', '.avi', '.webm', '.ts'}
BASE = ['ffmpeg', '-nostdin', '-hide_banner', '-v', 'error', '-xerror']
LOCAL = ['-protocol_whitelist', 'file,pipe']


def probe(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in VIDEO:
        raise ValueError(f'Expected a local video file: {path.name}')
    data = json.loads(sp.check_output(['ffprobe', '-v', 'error', *LOCAL,
                                      '-show_streams', '-show_format', '-of', 'json', str(path)]))
    videos = [s for s in data['streams'] if s['codec_type'] == 'video'
              and not s.get('disposition', {}).get('attached_pic')]
    if not videos:
        raise ValueError(f'No video stream in {path.name}')
    v = videos[0]
    if v.get('color_transfer') in ('smpte2084', 'arib-std-b67'):
        raise ValueError('HDR input needs a color-managed SDR plate before tracking')
    if v.get('sample_aspect_ratio', '1:1') not in ('1:1', '0:1', 'N/A'):
        raise ValueError('Convert non-square pixels to display dimensions before tracking')
    w, h = v['width'], v['height']
    angle = next((d['rotation'] for d in v.get('side_data_list', []) if 'rotation' in d),
                 v.get('tags', {}).get('rotate', 0))
    if int(float(angle)) % 90:
        raise ValueError('Bake arbitrary rotation into the input video first')
    if int(float(angle)) % 180:
        w, h = h, w
    rates = [Fraction(v[k]) for k in ('avg_frame_rate', 'r_frame_rate')
             if v.get(k) not in ('0/0', None, 'N/A') and 0 < Fraction(v[k]) <= 240]
    if not rates:
        raise ValueError('Input has no usable frame rate')
    normalize = len(rates) > 1 and rates[0] != rates[1]
    # VFR inputs retain their presentation time in the CFR output via the fps filter.
    fps = rates[0] if not normalize else rates[0].limit_denominator(1001)
    fmt = data['format']
    start = float(fmt.get('start_time', 0))
    audio = [s for s in data['streams'] if s['codec_type'] == 'audio']
    return dict(path=str(path), width=w, height=h, index=v['index'], fps=str(fps),
                normalized=normalize, frames=int(v.get('nb_frames') or 0),
                duration=float(v.get('duration') or fmt.get('duration') or 0),
                offset=start-float(v.get('start_time', start)),
                audio=[a['codec_name'] for a in audio],
                codec=v['codec_name'], color=v.get('color_space', 'auto'),
                transfer=v.get('color_transfer', 'bt709'))


def read_image(path):
    img = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f'Cannot decode {path.name}')
    if img.dtype == np.uint16:
        img = (img / 257).round().astype(np.uint8)
    if img.ndim == 2:
        return cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[:, :, 3:].astype('float32') / 255
        return (img[:, :, :3]*a + 16*(1-a)).round().astype(np.uint8)
    return img


@contextmanager
def decoded(info, target_rate=None):
    """Decode a single pass. Use the same displayed orientation for tracking and compositing."""
    filters = []
    if target_rate or info['normalized']:
        filters.append('fps=fps=' + str(target_rate or info['fps']) + ':round=near')
    matrix = 'bt709' if info['color'] == 'bt709' else 'auto'
    filters.append('scale=in_color_matrix=' + matrix + ':out_range=full:flags=bicubic+accurate_rnd+full_chroma_int')
    cmd = [*BASE, *LOCAL, '-i', info['path'], '-map', '0:' + str(info['index']),
           '-vf', ','.join(filters), '-fps_mode', 'passthrough', '-pix_fmt', 'bgr24',
           '-f', 'rawvideo', 'pipe:1']
    h, w = info['height'], info['width']
    with sp.Popen(cmd, stdout=sp.PIPE) as proc:
        def iterator():
            while True:
                buf = proc.stdout.read(h*w*3)
                if not buf:
                    if proc.wait():
                        raise RuntimeError('FFmpeg failed decoding the input')
                    return
                if len(buf) != h*w*3:
                    raise RuntimeError('Incomplete raw frame')
                yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        try:
            yield iterator()
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.stdout.close()


def inserts(path, fps, loop):
    if path.suffix.lower() in STILLS:
        still = read_image(path)
        while True:
            yield still
    info = probe(path)
    while True:
        last = None
        with decoded(info, fps) as pictures:
            for last in pictures:
                yield last
        if last is None:
            raise ValueError(f'No usable frames from {path.name}')
        if not loop:
            while True:
                yield last


@contextmanager
def encoder(dst, src, size, count, mute, crf):
    w, h = size
    cmd = [*BASE, '-n', '-f', 'rawvideo', '-pixel_format', 'bgr24',
           '-video_size', f'{w}x{h}', '-framerate', src['fps'], '-i', 'pipe:0']
    if not mute and src['audio']:
        cmd += ['-itsoffset', str(src['offset']), *LOCAL, '-i', src['path'], '-map', '0:v:0', '-map', '1:a']
        for j, codec in enumerate(src['audio']):
            if codec in {'aac','alac','mp3','ac3','eac3'}:
                cmd += [f'-c:a:{j}', 'copy']
            else:
                cmd += [f'-c:a:{j}', 'aac', f'-b:a:{j}', '192k']
        cmd += ['-t', str(float(count / Fraction(src['fps'])))]
    else:
        cmd += ['-map', '0:v:0', '-an']
    trc = 'iec61966-2-1' if src['transfer'] == 'iec61966-2-1' else 'bt709'
    cmd += ['-vf','scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_inp,format=yuv420p',
            '-c:v','libx264','-threads','10','-preset','fast','-crf',str(crf),
            '-colorspace','bt709','-color_primaries','bt709','-color_trc',trc,'-color_range','tv',
            '-movflags','+faststart','-map_metadata','-1',str(dst)]
    with sp.Popen(cmd, stdin=sp.PIPE) as proc:
        try:
            yield proc.stdin
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('FFmpeg failed encoding the output')
        finally:
            if proc.poll() is None:
                proc.terminate()
