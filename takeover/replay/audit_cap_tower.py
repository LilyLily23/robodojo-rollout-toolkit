"""Read CAP head-camera clips around restore boundaries and flag persistent new board silhouettes."""

import base64
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

ROOT = Path('/mnt/public/CAP-20261124/lerobot/full_with_state_v2/tower')
WIDTH, HEIGHT, FPS = 320, 240, 25
ROI = (118, 130, 212, 151)
cv2.setNumThreads(1)


def head_files():
    files = sorted((ROOT/'videos/observation.images.head').glob('chunk-*/*.mp4'))
    for path in files:
        info = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                                        '-show_entries','stream=nb_frames,width,height,avg_frame_rate',
                                        '-of','json',str(path)], timeout=30)
        [stream] = json.loads(info)['streams']
        if (stream['width'], stream['height'], stream['avg_frame_rate']) != (WIDTH, HEIGHT, '25/1'):
            raise ValueError(f'Unexpected CAP layout in {path}')
        yield path, int(stream['nb_frames'])


def jobs(episodes, files: Iterable):
    total = 0
    for row in episodes:
        for boundary in row['restore_boundaries_before_steps']:
            clip = int(boundary) - row['first_native_step']
            lo, hi = max(0, clip - 5), min(row['frames'], clip + 38)
            pos = total + lo
            file = None
            for path, count in files:
                if pos + hi-lo <= count:
                    file = path
                    break
                if pos < count:
                    raise ValueError(f'CAP episode restore spans two video files: {row["case"]}')
                pos -= count
            if file is None:
                raise ValueError(f'No CAP video data for {row["case"]} S{boundary}')
            yield (row['case'], row['episode_index'], boundary, file, pos, hi-lo, clip-lo)
        total += row['frames']


def extent(bits):
    runs = np.diff(np.r_[0, bits.astype(np.int8), 0])
    begin, end = np.flatnonzero(runs == 1), np.flatnonzero(runs == -1)
    return int((end-begin).max(initial=0))


def classify(case, *, resize=False):
    label, episode, boundary, path, pos, length, split = case
    scale = ['-vf', f'scale={WIDTH}:{HEIGHT}:flags=area'] if resize else []
    if split == 0 or length - split < 10:
        return {'case': label, 'episode': episode, 'restore_step': boundary,
                'frames': length, 'insufficient_context': True}
    raw = subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-threads','1',
                                   '-ss',f'{pos/FPS:.5f}','-i',str(path),'-map','0:v:0',
                                   *scale,'-frames:v',str(length),'-c:v','rawvideo','-threads:v','1',
                                   '-pix_fmt','rgb24','-f','rawvideo','-'], timeout=90)
    rgb = np.frombuffer(raw,np.uint8).reshape(length,HEIGHT,WIDTH,3)
    x0,y0,x1,y1 = ROI
    gray = np.stack([cv2.cvtColor(f[y0:y1,x0:x1],cv2.COLOR_RGB2GRAY) for f in rgb])
    baseline = np.median(gray[:split],axis=0)
    early = np.median(gray[split+2:split+10],axis=0)
    later = np.median(gray[-8:],axis=0)
    change = (baseline < 143) & (early > 153) & (early-baseline >= 28)
    persisted = change & (later > 147) & (later-baseline >= 22)
    rows = np.array([extent(r) for r in persisted])
    result = {'case':label,'episode':episode,'restore_step':boundary,'frames':length,
              'new_bright_fraction':float(change.mean()),'persisted_fraction':float(persisted.mean()),
              'maximum_contiguous_run':int(rows.max(initial=0)),'rows_with_run_32':int((rows>=32).sum())}
    if persisted.mean() >= 0.16 and (rows >= 32).sum() >= 4:
        result['candidate'] = True
        stills = []
        for index in (split-1,split+2,length-1):
            ok, png = cv2.imencode('.jpg',cv2.cvtColor(rgb[index],cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85])
            if not ok:
                raise RuntimeError('Could not encode a CAP review frame')
            stills.append(base64.b64encode(png).decode('ascii'))
        result['review_frames'] = stills
    return result


def main():
    episodes = json.loads((ROOT/'CAP_EPISODES.json').read_bytes())
    files = list(head_files())
    if sum(n for _,n in files) != sum(row['frames'] for row in episodes):
        raise ValueError('CAP video and metadata length disagree')
    with ThreadPoolExecutor(max_workers=3) as pool:
        scan = list(pool.map(classify,jobs(episodes,files)))
    print(json.dumps({'episodes':len(episodes),'boundaries':len(scan),'roi':ROI,'rows':scan}))


if __name__ == '__main__':
    main()
