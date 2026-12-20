"""Compose an offline front-camera replay. Tracking sees only RGB detector outputs."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sim import writer
from street import K

ROOT = Path('runs/drive/00')
BG = '#0b141e'
PANEL = '#111f2d'
WHITE = '#eef6ff'
DIM = '#a0b6c9'
TEAL = '#54ebd0'
AMBER = '#ffbf58'
LINE = '#294051'
BLUE = '#7abaff'


def iou(a, b):
    wh = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = wh.prod()
    return intersection / max(1., (a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod() - intersection)


def track(predictions):
    """One pedestrian. Confirm on three consecutive frames, coast for at most 5."""
    box = None
    age = misses = 0
    velocity = np.zeros(4)
    for detections in predictions:
        best, score, quality = None, None, 0.
        for x1, y1, x2, y2, conf in detections:
            candidate = np.array([x1, y1, x2, y2])
            if not (.12 < (x2-x1) / max(1, y2-y1) < .95):
                continue
            overlap = 1. if box is None else iou(box + velocity, candidate)
            if overlap < .2 or (age < 3 and conf < .5):
                continue
            if conf + overlap > quality:
                best, score, quality = candidate, conf, conf + overlap
        if best is not None:
            if box is None:
                box = best
                velocity[:] = 0
            else:
                residual = best - box - velocity
                box = box + velocity + .52 * residual
                velocity += .09 * np.tile((residual[:2] + residual[2:]) / 2, 2)
            age += 1
            misses = 0
        elif age >= 3 and misses < 5:
            box = box + velocity
            misses += 1
        else:
            box, age = None, 0
        yield (box.copy(), score) if age >= 3 else (None, None)


@lru_cache(None)
def font(size, bold, latin):
    weight = 'Bold' if bold else 'Regular'
    if latin:
        path = '/usr/share/fonts/truetype/dejavu/DejaVuSans' + ('-Bold' if bold else '') + '.ttf'
        return ImageFont.truetype(path, size)
    return ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc', size, index=2)


def text(d, x, y, msg, size=18, color=WHITE, bold=False, anchor='lm'):
    d.text((x, y), msg, fill=color, font=font(size, bold, msg.isascii()), anchor=anchor)


def marker(d, box, score):
    x1, y1, x2, y2 = np.rint(box * 2).astype(int) + [-9, -14, 9, 7]
    color = TEAL if score is not None else AMBER
    label = f'行人   {score:.0%}' if score is not None else '短时预测'
    for x, sx in [(x1, 1), (x2, -1)]:
        for y, sy in [(y1, 1), (y2, -1)]:
            d.line([(x+sx*14, y), (x, y), (x, y+sy*14)], color, 4)
    cx = (x1+x2)//2
    d.rounded_rectangle((cx-59, y1-42, cx+59, y1-7), 6, color)
    text(d, cx, y1-25, label, 18, BG, True, 'mm')


def overhead(row):
    # Local X / optical Z; only scenario geometry, never fed to the tracker.
    img = Image.new('RGB', (860, 448), PANEL)
    d = ImageDraw.Draw(img)
    x, _, z = row['foot_camera']
    scale = min(24, 175 / (z + 1))
    def px(a, b):
        return (round(430+2*a*scale), round(376-2*b*scale))
    d.rectangle([px(-1.25, 30), px(1.25, 0)], '#1c3e49')
    for i in range(5, 26, 5):
        y = px(0, i)[1]
        d.line((90, y, 830, y), LINE, 2)
        text(d, 6, y, f'{i} m', 28, DIM)
    for sign in (-1, 1):
        d.line([px(sign*1.25, 0), px(sign*1.25, 30)], '#42837f', 3)
    for car in row['parked']:
        d.polygon([px(*p) for p in car], '#456078', outline='#8aa2b9', width=2)
    d.rounded_rectangle((400, 353, 460, 441), 12, TEAL)
    d.rounded_rectangle((408, 370, 452, 395), 5, '#1c4b55')
    text(d, 380, 403, '自车', 29, TEAL, True, 'rm')
    u, v = px(x, z)
    d.ellipse((u-23, v-23, u+23, v+23), outline=AMBER, width=3)
    d.ellipse((u-12, v-12, u+12, v+12), AMBER)
    d.line([(u-19, v), (u-57, v), (u-48, v-9), (u-57, v), (u-48, v+9)], AMBER, 4)
    return img.resize((430, 224), Image.Resampling.LANCZOS)


def alerts(results):
    """Pinhole heuristic using apparent person height, with hysteresis at the edges."""
    active = False
    for box, score in results:
        if box is None:
            active = False
        elif score is not None:
            x1, y1, x2, y2 = box
            offset = 1.75 * ((x1+x2)/2 - K[0, 2]) / max(y2-y1, 1)
            active = bool(abs(offset) < (1.5 if active else 1.2))
        yield active


def dashboard(frame, row, result, fps, total, alert):
    box, score = result
    i = row['frame']
    x, _, z = row['foot_camera']
    speed = row['kmh']
    image = Image.new('RGB', (1408, 792), BG)
    d = ImageDraw.Draw(image)
    for offset, color in [(0, TEAL), (13, BLUE)]:
        d.polygon([(26+offset, 45), (39+offset, 18), (48+offset, 18), (35+offset, 45)], color)
    text(d, 78, 32, 'DriveAvatar', 26, WHITE, True)
    text(d, 262, 32, '前向行人感知', 21, DIM)
    text(d, 980, 32, 'KITTI-360   /   00', 17, DIM, True)
    text(d, 1195, 32, '3DGS 回放', 18, TEAL, True)
    text(d, 1380, 32, f'{i/fps:04.1f} s', 20, WHITE, True, 'rm')
    front = Image.fromarray(frame)
    if box is not None:
        marker(ImageDraw.Draw(front), box, score)
    image.paste(front, (0, 64))
    if alert:
        d.rounded_rectangle((599, 83, 809, 132), 10, '#352b1f', outline=AMBER, width=2)
        d.polygon([(619, 120), (632, 94), (645, 120)], fill=AMBER)
        text(d, 632, 111, '!', 16, BG, True, 'mm')
        text(d, 662, 107, '车前有行人', 22, AMBER, True)
    d.rectangle((0, 440, 1408, 444), LINE)
    d.rectangle((0, 440, int(1408*(i+1)/total), 444), TEAL)
    for left, right in [(20, 411), (427, 911), (927, 1387)]:
        d.rounded_rectangle((left, 462, right, 773), 16, PANEL)
    text(d, 42, 495, '模拟驾驶', 20, WHITE, True)
    state = '停车让行' if speed < .1 else ('减速中' if i/fps >= 2.6 else '向前行驶')
    text(d, 385, 495, state, 19, TEAL, True, 'rm')
    text(d, 40, 557, f'{speed:.1f}', 63, WHITE, True)
    text(d, (212 if speed >= 10 else 165), 572, 'km/h', 19, DIM)
    d.line((42, 608, 385, 608), LINE, 2)
    text(d, 42, 641, '行人前向深度 Z', 18, DIM)
    text(d, 385, 641, f'{z:.1f} m', 22, AMBER, True, 'rm')
    text(d, 42, 684, '相对车身横向位置', 18, DIM)
    text(d, 385, 684, f'{"右" if x>0 else "左"}  {abs(x):.1f} m', 21, WHITE, True, 'rm')
    text(d, 42, 737, '预设减速轨迹  /  位置来自仿真', 16, DIM)
    text(d, 448, 495, '前视局部', 20, WHITE, True)
    if box is None:
        label, color = '尚未确认行人', DIM
        cx, cy = 704, 210
    else:
        label, color = (f'行人  ·  {score:.0%}', TEAL) if score is not None else ('短时预测', AMBER)
        cx, cy = box[:2] + box[2:]
    text(d, 890, 495, label, 18, color, True, 'rm')
    # Enlarge the unannotated RGB, centred only on the confirmed image track.
    cx, cy = np.clip(np.rint([cx, cy]).astype(int), [211, 110], [1197, 266])
    patch = cv2.resize(frame[cy-110:cy+110, cx-211:cx+211], (442, 230), interpolation=cv2.INTER_CUBIC)
    image.paste(Image.fromarray(patch), (448, 521))
    text(d, 947, 495, '俯视位置', 20, WHITE, True)
    text(d, 1366, 495, '仿真几何', 17, DIM, False, 'rm')
    image.paste(overhead(row), (942, 525))
    return np.asarray(image)


def main():
    info = json.loads((ROOT/'drive.json').read_text())
    rows, fps = info['frames'], info['fps']
    frames = np.load(ROOT/'rgb.npy', mmap_mode='r')
    assert len(rows) == len(frames)
    results = list(track(row['detections'] for row in rows))
    hits = [i for i, (_, score) in enumerate(results) if score is not None]
    print('confirmed detections', len(hits), 'first/last', hits[:1], hits[-1:],
          'coasting', [i for i,(box,s) in enumerate(results) if box is not None and s is None], flush=True)
    warnings = list(alerts(results))
    print('warning transitions', np.flatnonzero(np.diff(warnings)) + 1, flush=True)
    traces = [dict(frame=i, box=b.tolist() if b is not None else None, confidence=s,
                   warning=warnings[i]) for i,(b,s) in enumerate(results)]
    (ROOT/'tracking.json').write_text(json.dumps(traces))
    stream = writer(ROOT/'drive.mp4', 1408, 792, fps)
    clean = writer(ROOT/'front.mp4', 1408, 376, fps)
    preview = []
    try:
        for i, (frame, row, result) in enumerate(zip(frames, rows, results)):
            image = dashboard(frame, row, result, fps, len(rows), warnings[i])
            stream.send(image)
            clean.send(frame)
            if i in (45, 108, 156, 195, 249):
                Image.fromarray(image).save(ROOT/f'frame{i}.png')
            if i % 4 == 0:
                small = Image.fromarray(image).resize((768, 432), Image.Resampling.LANCZOS)
                preview.append(small.quantize(192, method=Image.Quantize.MEDIANCUT))
    finally:
        stream.close()
        clean.close()
    ticks = np.rint(np.minimum(np.arange(len(preview)+1)*4, len(rows))*100/fps).astype(int)
    preview[0].save(ROOT/'drive.gif', save_all=True, append_images=preview[1:],
                    duration=(np.diff(ticks)*10).tolist(), loop=0)


if __name__ == '__main__':
    main()
