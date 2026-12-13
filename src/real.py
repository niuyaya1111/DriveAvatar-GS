"""A separate, person-enriched real image sanity check; no fitting, no synthetic augmentation."""

from detect import (
    detect,
    ssdlite320_mobilenet_v3_large,
    torch,
    cv2,
    np,
    json,
    IOU,
    box_iou,
)
from sim import box, W, H, Path
import zipfile, sys

SAMPLES = [(6, 8014), (9, 1786), (10, 810)]


def fetch_images():
    sys.path.insert(0, "tools")
    from fetch import fetch

    for s, i in SAMPLES:
        fetch((s, 0, i, 32))


def match(pred, gt):
    if not len(pred) or not gt:
        return 0
    iou = box_iou(pred[:, :4], torch.tensor(gt, dtype=torch.float32))
    hits = 0
    for row in iou:
        if row.max() >= IOU:
            hits += 1
            iou[:, row.argmax()] = -1
    return hits


@torch.inference_mode()
def main():
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(
        torch.load("weights/ssd.pth", map_location="cpu", weights_only=True)
    )
    model.cuda().eval()
    z = zipfile.ZipFile("data/semantic.zip")
    results = {}
    for s, i in SAMPLES:
        imgs = []
        labels = []
        for j in range(i, i + 32):
            key = f"data_2d_semantics/train/2013_05_28_drive_{s:04}_sync/image_00/instance/{j:010}.png"
            if key not in z.NameToInfo:
                continue
            raw = cv2.imdecode(np.frombuffer(z.read(key), np.uint8), -1)[1::2, 1::2]
            gt = []
            for k in np.unique(raw):
                if 24000 <= k < 25000:
                    r = box(raw == k)
                    if r[3] - r[1] >= 24 and r[2] - r[0] >= 5:
                        gt.append(r)
            img = cv2.imread(f"data/{s:02}/0/{j:010}.png")
            imgs.append(
                cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            )
            labels.append(gt)
        info = {"frames": len(imgs), "targets": sum(map(len, labels))}
        for mode in [0, 1]:
            pred = []
            for k in range(0, len(imgs), 8):
                pred.extend(detect(model, imgs[k : k + 8], mode))
            hits = sum(match(a, b) for a, b in zip(pred, labels))
            info[["full", "tiled"][mode]] = dict(
                hits=hits, candidates=sum(map(len, pred))
            )
        print(s, info)
        results[s] = info
    Path("runs/real.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    if "fetch" in sys.argv:
        fetch_images()
    else:
        main()
