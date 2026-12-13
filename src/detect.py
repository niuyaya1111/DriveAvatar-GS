"""Evaluate frozen COCO SSDLite on the encoded clips. Fixed sliding crops use no labels."""

import json, numpy as np, torch, cv2, time
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.ops import box_iou, nms
from sim import ROOT, W, H

CONF = 0.30
IOU = 0.50


def detect(model, images, crop):
    x = (
        torch.as_tensor(np.stack(images), device="cuda").permute(0, 3, 1, 2).float()
        / 255
    )
    starts = [0, 154, 308, 462] if crop else [0]
    w = 242 if crop else W
    out = model([frame[:, :, a : a + w] for frame in x for a in starts])
    preds = []
    for i in range(len(x)):
        boxes = []
        scores = []
        for j, a in enumerate(starts):
            r = out[i * len(starts) + j]
            ok = (r["labels"] == 1) & (r["scores"] >= CONF)
            b = r["boxes"][ok].clone()
            b[:, [0, 2]] += a
            boxes.append(b)
            scores.append(r["scores"][ok])
        b, p = torch.cat(boxes), torch.cat(scores)
        keep = nms(b, p, 0.45)
        preds.append(torch.cat((b[keep], p[keep, None]), 1).cpu())
    return preds


def score(det, gt):
    if gt is None or not len(det):
        return 0.0
    return box_iou(det[:, :4], torch.tensor([gt], dtype=torch.float32)).max().item()


def summarize(rows):
    result = {}
    for name, cond in [
        ("0-30", lambda v, d: 0 < v <= 0.3),
        ("30-70", lambda v, d: 0.3 < v <= 0.7),
        ("70-100", lambda v, d: v > 0.7),
        ("near", lambda v, d: d <= 10),
        ("far", lambda v, d: d > 10),
        ("all", lambda v, d: True),
    ]:
        group = {}
        for r in rows:
            if r["eligible"] and cond(r["vis"], r["dist"]):
                group.setdefault(r["clip"], []).append(
                    [r["full"] >= IOU, r["tiled"] >= IOU]
                )
        if group:
            per = np.stack([np.mean(x, 0) for x in group.values()])
            flat = np.concatenate(list(group.values()))
            result[name] = dict(
                n_frames=len(flat),
                n_clips=len(per),
                macro=per.mean(0).tolist(),
                pooled=flat.mean(0).tolist(),
            )
    return result


@torch.inference_mode()
def main():
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(
        torch.load("weights/ssd.pth", map_location="cpu", weights_only=True)
    )
    model.eval().cuda()
    rows = []
    runtime = np.zeros(2)
    for path in sorted(ROOT.glob("*/meta.json")):
        clip = path.parent
        meta = json.loads(path.read_text())
        cap = cv2.VideoCapture(str(clip / "rgb.mp4"))
        frames = []
        for _ in meta["frames"]:
            ok, bgr = cap.read()
            assert ok and bgr.shape == (H, W, 3)
            frames.append(bgr[:, :, ::-1])
        cap.release()
        pred = []
        for j in range(0, len(frames), 10):
            both = []
            for mode in (0, 1):
                t = time.perf_counter()
                both.append(detect(model, frames[j : j + 10], mode))
                runtime[mode] += time.perf_counter() - t
            pred.extend(zip(*both))
        saved = []
        for f, (a, b) in zip(meta["frames"], pred):
            box = f["box"]
            x, y, r, t = f["full_box"]
            rows.append(
                dict(
                    clip=clip.name,
                    frame=f["frame"],
                    vis=f["visible"],
                    dist=f["distance"],
                    eligible=box is not None
                    and t - y >= 24
                    and x > 0
                    and y > 0
                    and r < W
                    and t < H,
                    full=score(a, box),
                    tiled=score(b, box),
                )
            )
            saved.append(dict(full=a.tolist(), tiled=b.tolist()))
        (clip / "pred.json").write_text(json.dumps(saved))
        print(clip.name, len(rows))
    result = summarize(rows)
    result["seconds"] = runtime.tolist()
    result["clips"] = len(set(x["clip"] for x in rows))
    print(result)
    (ROOT / "detection.json").write_text(json.dumps(result, indent=2))
    (ROOT / "matches.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
