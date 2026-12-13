"""Offline annotation: holdout targets may use their own predictions, never another holdout."""

from street import K, H, W, TRAIN, TEST, RAYS, load, Path, np, cv2, json, time
import zipfile, sys

VALID = [7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33]


def truth(z, s, i):
    key = f"data_2d_semantics/train/2013_05_28_drive_00{s}_sync/image_00/semantic/{i:010}.png"
    raw = cv2.imdecode(np.frombuffer(z.read(key), np.uint8), -1)[1::2, 1::2]
    return np.where(
        np.isin(raw, VALID), np.where(raw == 7, 0, np.where(raw == 8, 1, 2)), 255
    ).astype("uint8")


def warp(c2w, z, i, j):
    t = np.linalg.inv(c2w[j]) @ c2w[i]
    pt = RAYS * z[..., None]
    src = pt @ t[:3, :3].astype("f").T + t[:3, 3].astype("f")
    xy = src[..., :2] * K[0, 0] / src[..., 2:].clip(0.1) + K[:2, 2].astype("f") - 0.5
    return xy, src[..., 2]


def fuse(d, z, i, check=True):
    p = d["prob"][i]
    acc = p.copy()
    weight = np.ones((H, W), "f")
    diff = np.zeros_like(weight)
    support = np.zeros((H, W), np.uint8)
    for j in (i - 2, i - 1, i + 1, i + 2):
        if j not in TRAIN:
            continue
        xy, zj = warp(d["c2w"], z[i], i, j)
        q = cv2.remap(d["prob"][j], xy, None, cv2.INTER_LINEAR)
        seen = cv2.remap(z[j], xy, None, cv2.INTER_NEAREST)
        ok = (z[i] > 0) & (zj > 0.3) & (seen > 0) & (q.sum(-1) > 0.99)
        residual = np.abs(seen - zj) / zj.clip(0.5)
        if check:
            ok &= residual < 0.12
        w = ok * q.max(-1)
        diff += w * np.abs(p - q).sum(-1) / 2
        support += ok
        acc += w[..., None] * q
        weight += w
    return acc / weight[..., None], diff / weight, support


def entropy(p):
    return -(p * np.log(p.clip(1e-8))).sum(-1)


def tiles(x):
    return x.reshape(4, 47, 16, 44).sum((1, 3)).ravel()


def boundary(x, mask, k):
    m = np.uint8(x == k)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) * cv2.erode(
        mask.astype("uint8"), np.ones((3, 3), np.uint8)
    )


def evaluate(s, zfile, version="plus"):
    root = Path("runs", s)
    d = load(s)
    d["prob"] = d["prob"].astype("f")
    gs = dict(np.load(root / version / "views.npz"))
    depth = np.where((gs["alpha"] > 0.7) & (gs["depth"] < 82), gs["depth"], 0)
    inputs = dict(A=None, B=d["depth"], C=depth, D=depth)
    outputs = {}
    for name, z in inputs.items():
        counts = np.zeros((2, 6))
        seconds = 0
        scores = []
        preds = []
        for i in TEST:
            t = time.perf_counter()
            p = d["prob"][i]
            q, div, n = (
                (p, 0, np.zeros((H, W))) if z is None else fuse(d, z, i, name != "D")
            )
            y = q.argmax(-1).astype("uint8")
            seconds += time.perf_counter() - t
            gt = truth(zfile, s, d["ids"][i])
            mask = gt != 255
            preds.append(y)
            for k in range(2):
                a, b = boundary(y, mask, k), boundary(gt, mask, k)
                kernel = np.ones((5, 5), np.uint8)
                counts[k] += [
                    ((y == k) & (gt == k)).sum(),
                    (((y == k) | (gt == k)) & mask).sum(),
                    (a * cv2.dilate(b, kernel)).sum(),
                    a.sum(),
                    (b * cv2.dilate(a, kernel)).sum(),
                    b.sum(),
                ]
            err = (gt != y) & mask
            scores.extend(
                np.stack(
                    [
                        tiles(entropy(p)),
                        tiles(entropy(q) + 2 * div),
                        tiles(err),
                        tiles(mask),
                    ],
                    1,
                )
            )
        inter, union, tp, pr, tr, rec = counts.T
        iou = inter / union
        f1 = 2 / (pr / tp + rec / tr)
        a = np.array(scores)
        k = len(a) // 10
        result = dict(
            road=iou[0],
            sidewalk=iou[1],
            mean=iou.mean(),
            bf1=f1.mean(),
            seconds=seconds,
        )
        for j, label in enumerate(["entropy", "review"]):
            top = np.argsort(-a[:, j], kind="stable")[:k]
            left = a.sum(0) - a[top].sum(0)
            result[label] = a[top, 2].sum() / a[:, 2].sum()
            result[label + "_risk"] = left[2] / left[3]
            result[label + "_coverage"] = left[3] / a[:, 3].sum()
            if name == "C" and j == 1:
                queue = [
                    dict(
                        frame=int(d["ids"][TEST[h // 64]]),
                        x=int(h % 16 * 44),
                        y=int(h % 64 // 16 * 47),
                        score=float(a[h, 1]),
                    )
                    for h in top
                ]
                (root / version / "review.json").write_text(json.dumps(queue, indent=2))
        result["error_rate"] = a[:, 2].sum() / a[:, 3].sum()
        outputs[name] = result
        np.save(root / version / f"{name}.npy", preds)
        print(s, name, *[round(float(v), 4) for v in result.values()])
    (root / version / "fusion.json").write_text(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    with zipfile.ZipFile("data/semantic.zip") as z:
        for s in sys.argv[1:]:
            evaluate(s, z)
