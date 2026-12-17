"""Show the personalized walking avatar and two street views at 30 fps."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physho_avatar import PersonalizedActor
from sim import writer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--avatar", type=Path, required=True)
    ap.add_argument("--streets", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 19)
    small = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 15)
    clips = [("00_z7_yaw90_sh4", "街景 00：从车后步行穿出"), ("05_z7_yaw90_sh4", "街景 05：同一人物与步行动作")]
    caps = [cv2.VideoCapture(str(args.streets / name / "rgb.mp4")) for name, _ in clips]
    with torch.inference_mode():
        actor = PersonalizedActor(args.avatar)
        camera = actor.meta["source_preview"]
        fps = actor.meta["fps"]
        stream = writer(args.output / "walking.mp4", 974, 520, fps)
        samples = []
        for f in range(len(actor.meta["source_frames"])):
            out, alpha = actor.draw(f, camera["K"], camera["width"], camera["height"])
            portrait = Image.fromarray(np.uint8(np.clip((out[:, :, :3]+1-alpha[..., None])*255, 0, 255)))
            canvas = Image.new("RGB", (974, 520), (247, 249, 251))
            canvas.paste(portrait, (0, 36))
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 7), "个人高斯人物 · SMPL-H 步行", font=small, fill=(25, 35, 48))
            for j, ((_, title), cap) in enumerate(zip(clips, caps)):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Missing video frame {f}")
                y = j*242
                canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (270, y+36))
                draw.text((282, y+7), title, font=font, fill=(25, 35, 48))
            draw.text((282, 490), "车辆占用检查 · 姿态与根位移同步 · 30 fps 回放", font=font, fill=(40, 50, 65))
            stream.send(np.asarray(canvas).copy())
            if f == 17:
                canvas.save(args.output / "preview.png")
            if f in (0, 8, 17, 25):
                samples.append(portrait)
        stream.close()
        phases = Image.new("RGB", (1080, 516), "white")
        draw = ImageDraw.Draw(phases)
        for i, picture in enumerate(samples):
            phases.paste(picture, (270*i, 36))
            draw.text((270*i+15, 8), f"步态相位 {i+1}", font=small, fill=(25, 35, 48))
        phases.save(args.output / "gait_phases.png")
    for cap in caps:
        cap.release()
    check = cv2.VideoCapture(str(args.output / "walking.mp4"))
    decoded = 0
    while check.read()[0]:
        decoded += 1
    check.release()
    assert decoded == len(actor.meta["source_frames"])
    print(f"Verified {decoded} preview frames at {fps:g} fps", flush=True)


if __name__ == "__main__":
    main()
