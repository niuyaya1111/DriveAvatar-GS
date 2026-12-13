"""Rectified KITTI-360, camera axes right/down/forward. All arrays are RGB."""

from pathlib import Path
import cv2, numpy as np, torch, json, time
from torch.nn import functional as F

W, H = 704, 188
START = {"02": 4391, "00": 250, "03": 20, "05": 100}
N = 100
TRAIN = np.where(np.arange(N) % 5 != 4)[0]
TEST = np.where(np.arange(N) % 5 == 4)[0]
cal = {
    x.split(":")[0]: x.split(":")[1]
    for x in Path("data/calibration/perspective.txt").read_text().splitlines()
}
P = lambda i: np.fromstring(cal[f"P_rect_0{i}"], sep=" ").reshape(3, 4)
K = P(0)[:, :3].copy()
K[:2] *= 0.5
BASE = -P(1)[0, 3] / P(1)[0, 0]
Y, X = np.mgrid[:H, :W].astype("f")
RAYS = (np.stack([X + 0.5, Y + 0.5, np.ones_like(X)], -1) @ np.linalg.inv(K).T).astype(
    "f"
)
cv2.setNumThreads(3)


def load(s):
    return dict(np.load(f"runs/{s}/street.npz"))


def view(x):
    return np.uint8(np.clip(x * 255, 0, 255))


def stereo(a, b):
    def match(l, r):
        op = cv2.StereoSGBM_create(
            0,
            128,
            5,
            P1=200,
            P2=800,
            uniquenessRatio=8,
            speckleWindowSize=60,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        return op.compute(l, r) / 16.0

    l, r = [cv2.cvtColor(t, cv2.COLOR_RGB2GRAY) for t in (a, b)]
    dl = match(l, r)
    dr = match(r[:, ::-1], l[:, ::-1])[:, ::-1]
    y, x = np.mgrid[: l.shape[0], : l.shape[1]]
    valid = (dl > 4) & (
        np.abs(dl - dr[y, np.clip(np.rint(x - dl).astype(int), 0, l.shape[1] - 1)])
        < 1.5
    )
    return np.where(valid, -P(1)[0, 3] / dl.clip(1), 0)[1::2, 1::2].astype("f")


def prepare(s, model):
    t = time.time()
    root = Path("runs", s)
    root.mkdir(exist_ok=True, parents=True)
    raw = np.loadtxt(f"data/2013_05_28_drive_00{s}_sync/cam0_to_world.txt")
    poses = {int(x[0]): x[1:].reshape(4, 4) for x in raw}
    ids = np.arange(START[s], START[s] + N)
    c2w = np.stack([np.linalg.inv(poses[ids[0]]) @ poses[i] for i in ids])
    rgb, dep, prob, moving, cars = [], [], [], [], []
    for i in ids:
        a, b = [
            cv2.cvtColor(cv2.imread(f"data/{s}/{j}/{i:010}.png"), cv2.COLOR_BGR2RGB)
            for j in (0, 1)
        ]
        assert a.shape == b.shape == (376, 1408, 3)
        dep.append(stereo(a, b))
        rgb.append(cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA))
        inp = torch.as_tensor(a, device="cuda").float() / 255
        inp = (inp - inp.new_tensor([0.485, 0.456, 0.406])) / inp.new_tensor(
            [0.229, 0.224, 0.225]
        )
        logits = model(inp.permute(2, 0, 1)[None]).logits
        out = F.interpolate(logits, (H, W), mode="bilinear", align_corners=False)[
            0
        ].softmax(0)
        cls = out.argmax(0).cpu().numpy()
        moving.append(np.isin(cls, [11, 12, 17, 18]))
        cars.append(np.isin(cls, [13, 14, 15]))
        prob.append(torch.stack([out[0], out[1], out[2:].sum(0)], -1).cpu().numpy())
    np.savez(
        root / "street.npz",
        rgb=rgb,
        depth=dep,
        prob=np.float16(prob),
        moving=moving,
        cars=cars,
        c2w=c2w,
        ids=ids,
    )
    stats = dict(
        seconds=time.time() - t,
        coverage=float((np.stack(dep) > 0).mean()),
        peak_MB=torch.cuda.max_memory_allocated() / 1e6,
    )
    print(s, stats)
    (root / "prep.json").write_text(json.dumps(stats))
    cv2.imwrite(
        str(root / "contact.jpg"),
        np.vstack([cv2.resize(rgb[j], (528, 141)) for j in range(0, N, 15)])[
            :, :, ::-1
        ],
    )


if __name__ == "__main__":
    import sys
    from transformers import SegformerForSemanticSegmentation

    model = (
        SegformerForSemanticSegmentation.from_pretrained("weights/segformer")
        .eval()
        .cuda()
    )
    with torch.inference_mode():
        for s in sys.argv[1:]:
            prepare(s, model)
