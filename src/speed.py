"""Frozen SSDLite: keep the full softmax, decode only person candidates.
The fast path intentionally omits the cross-class final cap. Audit against saved predictions.
"""

from pathlib import Path
import time, zipfile, json
import numpy as np
import torch, cv2
from torchvision.ops import nms, clip_boxes_to_image
from detect import CONF, IOU, ROOT, W, H, score, detect, ssdlite320_mobilenet_v3_large
from real import real_data, match, SAMPLES

OUT = Path("runs/v2")
LAYOUTS = {
    "full": ([0], W),
    "square": ([0], W),
    "two": ([0, 304], 400),
    "three": ([0, 208, 416], 288),
    "four": ([0, 154, 308, 462], 242),
}


def fast(model, images, mode):
    starts, w = LAYOUTS[mode]
    x = (
        torch.as_tensor(np.stack(images), device="cuda").permute(0, 3, 1, 2).float()
        / 255
    )
    top = (W - H) // 2 if mode == "square" else 0
    if top:
        x = torch.nn.functional.pad(x, (0, 0, top, top), value=0.5)
    crops = [frame[:, :, a : a + w] for frame in x for a in starts]
    inp, _ = model.transform(crops, None)
    features = list(model.backbone(inp.tensors).values())
    head = model.head(features)
    anchors = model.anchor_generator(inp, features)[0]
    # SSD probabilities compete with all COCO classes, not just background.
    p = head["cls_logits"].softmax(-1)[..., 1]
    scores, idx = p.topk(min(model.topk_candidates, p.shape[1]), dim=1)
    b, k = idx.shape
    reg = head["bbox_regression"].gather(1, idx[..., None].expand(-1, -1, 4))
    boxes = model.box_coder.decode_single(
        reg.reshape(-1, 4), anchors[idx].reshape(-1, 4)
    )
    h0, w0 = inp.tensors.shape[-2:]
    boxes = clip_boxes_to_image(boxes, (h0, w0)).reshape(b, k, 4)
    # One transfer per batch instead of dozens of CUDA synchronizations per crop.
    results = torch.cat([boxes, scores[..., None]], -1).cpu()
    outputs = []
    for i in range(len(x)):
        parts = []
        for j, a in enumerate(starts):
            r = results[i * len(starts) + j]
            r = r[r[:, 4] >= CONF]
            if not len(r):
                continue
            r = r[nms(r[:, :4], r[:, 4], model.nms_thresh)]
            r[:, 0:4:2].mul_(w / w0).add_(a)
            r[:, 1:4:2].mul_((H + 2 * top) / h0).sub_(top).clamp_(0, H)
            parts.append(r[r[:, 3] > r[:, 1]])
        if parts:
            r = torch.cat(parts)
            outputs.append(r[nms(r[:, :4], r[:, 4], 0.45)])
        else:
            outputs.append(torch.empty(0, 5))
    return outputs


def timed(model, frames, mode):
    torch.cuda.synchronize()
    t = time.perf_counter()
    pred = (
        detect(model, frames, mode == "old4")
        if mode.startswith("old")
        else fast(model, frames, mode)
    )
    torch.cuda.synchronize()
    return pred, 1000 * (time.perf_counter() - t) / len(frames)


def frames_of(path):
    cap = cv2.VideoCapture(str(path / "rgb.mp4"))
    imgs = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        imgs.append(frame[:, :, ::-1])
    cap.release()
    assert len(imgs) == 60
    return imgs


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(
        torch.load("weights/ssd.pth", map_location="cpu", weights_only=True)
    )
    model.cuda().eval()
    paths = sorted(p.parent for p in ROOT.glob("*/meta.json"))
    warm = frames_of(paths[0])[:10]
    modes = list(LAYOUTS)
    for m in modes + ["old4"]:
        timed(model, warm, m)
    bench = {m: [] for m in ["old4", "four"]}
    # Same ten-frame batch from every third clip, alternating order.
    for i, path in enumerate(paths[::3]):
        imgs = frames_of(path)[20:30]
        for m in list(bench)[:: (-1 if i % 2 else 1)]:
            bench[m].append(timed(model, imgs, m)[1])
    print("paired ms/frame", {m: np.median(t) for m, t in bench.items()})
    rows = {m: [] for m in modes}
    cost = {m: [] for m in modes}
    for c, path in enumerate(paths):
        imgs = frames_of(path)
        labels = json.loads((path / "meta.json").read_text())["frames"]
        old = json.loads((path / "pred.json").read_text())
        for k in range(0, 60, 10):
            j = (c * 6 + k // 10) % len(modes)
            for m in modes[j:] + modes[:j]:
                preds, ms = timed(model, imgs[k : k + 10], m)
                cost[m].append(ms)
                for f, pred, ref in zip(labels[k : k + 10], preds, old[k : k + 10]):
                    record = dict(
                        clip=path.name,
                        frame=f["frame"],
                        vis=f["visible"],
                        dist=f["distance"],
                        hit=score(pred, f["box"]) >= IOU,
                        n=len(pred),
                    )
                    if m in ["full", "four"]:
                        base = torch.tensor(
                            ref["full" if m == "full" else "tiled"]
                        ).reshape(-1, 5)
                        record["equal"] = base.shape == pred.shape and torch.allclose(
                            base, pred, atol=1e-3, rtol=0
                        )
                    rows[m].append(record)
        print(path.name)
    result = {"paired_ms": bench, "synthetic": {}, "real": {}}
    for m, rs in rows.items():
        assert len(rs) == 1440
        summary = dict(
            hits=sum(r["hit"] for r in rs),
            candidates=sum(r["n"] for r in rs),
            mean_ms=np.mean(cost[m]),
            p50_ms=np.median(cost[m]),
            p95_ms=np.percentile(cost[m], 95),
        )
        if "equal" in rs[0]:
            summary["equal_frames"] = sum(r["equal"] for r in rs)
        for lo, hi in [(0, 0.3), (0.3, 0.7), (0.7, 1)]:
            groups = {}
            for r in rs:
                if lo < r["vis"] <= hi:
                    groups.setdefault(r["clip"], []).append(r["hit"])
            summary[str(lo)] = np.mean([np.mean(v) for v in groups.values()])
        result["synthetic"][m] = summary
        print(m, summary)
    with zipfile.ZipFile("data/semantic.zip") as z:
        for seq, start in SAMPLES:
            imgs, gt = real_data(z, seq, start)
            part = {"frames": len(imgs), "targets": sum(map(len, gt))}
            for m in modes:
                pred = []
                for k in range(0, len(imgs), 8):
                    pred.extend(fast(model, imgs[k : k + 8], m))
                part[m] = dict(
                    hits=sum(match(a, b) for a, b in zip(pred, gt)),
                    candidates=sum(map(len, pred)),
                )
            print(seq, part)
            result["real"][seq] = part
    (OUT / "speed.json").write_text(json.dumps(result, indent=2))
    (OUT / "frame_scores.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
