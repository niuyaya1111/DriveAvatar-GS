"""Package an actual walking run into GitHub-visible media; no GPU required."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        raise ValueError(f"Could not decode frame {index}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preview", type=Path, required=True)
    ap.add_argument("--streets", type=Path, required=True)
    ap.add_argument("--previous", type=Path)
    ap.add_argument("--output", type=Path, default=Path("docs/assets"))
    ap.add_argument("--results", type=Path, default=Path("docs/results"))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 18)
    for name in ("walking.mp4", "preview.png", "gait_phases.png"):
        shutil.copyfile(args.preview / name, args.output / name)
    shutil.copyfile(args.streets / "validation.json", args.results / "walking-validation.json")

    cap = cv2.VideoCapture(str(args.preview / "walking.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    gif, durations = [], []
    for index in range(0, count, 3):
        im = Image.fromarray(read_frame(cap, index))
        im.thumbnail((780, 420), Image.Resampling.LANCZOS)
        gif.append(im.quantize(colors=128))
        durations.append(round(min(3, count - index) / fps * 1000))
    cap.release()
    gif[0].save(args.output / "walking.gif", save_all=True, append_images=gif[1:],
                duration=durations, loop=0, optimize=True)

    clip = args.streets / "00_z10.4_yaw90_sh4"
    meta = json.loads((clip / "meta.json").read_text())
    masks = np.unpackbits(np.load(clip / "mask.npz")["masks"], axis=-1)[..., :meta["width"]].astype(bool)
    cap = cv2.VideoCapture(str(clip / "rgb.mp4"))
    canvas = Image.new("RGB", (1440, 790), (247, 249, 251))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 10), f"车辆避让修复 / 街景 00 / 实际起始 Z = {meta['depth']:g} m：完整与可见标签", font=font, fill=(25, 35, 48))
    for row, index in enumerate([0, 68, 135]):
        rgb = read_frame(cap, index)
        labels = np.zeros_like(rgb)
        labels[masks[index, 0]] = [244, 173, 48]
        labels[masks[index, 1]] = [53, 201, 157]
        y = 60 + row * 240
        canvas.paste(Image.fromarray(rgb), (16, y + 26))
        canvas.paste(Image.fromarray(labels), (736, y + 26))
        draw.text((16, y), f"帧 {index:03d} / 合成 RGB", font=font, fill=(25, 35, 48))
        fraction = meta["frames"][index]["visible_fraction"]
        draw.text((736, y), f"完整：橙+绿 / 可见：绿 / 可见率 {fraction:.1%}", font=font, fill=(25, 35, 48))
    cap.release()
    canvas.save(args.output / "occlusion_labels.png")

    if args.previous:
        for scene in ("00", "05"):
            canvas = Image.new("RGB", (1500, 500), "white")
            draw = ImageDraw.Draw(canvas)
            for row, (run, title) in enumerate([(args.previous, "修复前：起始路线进入车身"),
                                                (args.streets, "修复后：车辆避让与遮挡修正")]):
                clip = run / f"{scene}_z7_yaw90_sh4"
                meta = json.loads((clip / "meta.json").read_text())
                draw.text((12, row * 250 + 6),
                          f"街景 {scene} / {title} / 实际起始 Z={meta['depth']:g}m，朝向 {meta['yaw_degrees']:g}°",
                          font=font, fill=(25, 35, 48))
                cap = cv2.VideoCapture(str(clip / "rgb.mp4"))
                for j, index in enumerate([0, 34, 68, 102, 135]):
                    rgb = read_frame(cap, index)
                    crop = Image.fromarray(rgb[65:181, 300:640]).resize((300, 145))
                    canvas.paste(crop, (j * 300, row * 250 + 65))
                    draw.text((j * 300 + 5, row * 250 + 38), f"帧 {index}", font=font, fill=(25, 35, 48))
                cap.release()
            canvas.save(args.output / f"occlusion_comparison_{scene}.png")
    print(f"Published {count} frames at {fps:g} fps from {args.streets}")


if __name__ == "__main__":
    main()
