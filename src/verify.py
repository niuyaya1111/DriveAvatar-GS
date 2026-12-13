"""Reload all trained scenes and verify held-out views, masks, and comparisons."""

from fit import Path, load, gpu, render, K, TRAIN, TEST, torch, np, view, json
from street import START, H, W, cv2
from check import read
from fusion import warp, fuse
import sys


@torch.inference_mode()
def verify():
    report = {}
    assert len(TRAIN) == 80 and len(TEST) == 20 and not set(TRAIN) & set(TEST)
    for s, start in START.items():
        d = load(s)
        assert np.array_equal(d["ids"], np.arange(start, start + 100))
        root = Path("runs", s)
        for version in ["plus"] if s == "02" else ["base", "dense", "plus"]:
            p = root / version
            stats = read(p / "scores.json")
            assert list(map(int, stats["per_frame"])) == d["ids"][TEST].tolist()
            params = [
                gpu(x)
                for x in torch.load(
                    p / "model.pt", map_location="cpu", weights_only=True
                )
            ]
            assert len(params[0]) == stats["points"] and stats["steps"] == 1200
            with np.load(p / "views.npz") as ref:
                rgb = ref["rgb"][TEST]
            psnrs = []
            diffs = []
            for i, expected in zip(TEST, rgb):
                out, alpha = render(params, gpu(np.linalg.inv(d["c2w"][i])), gpu(K))
                assert torch.isfinite(out).all() and torch.isfinite(alpha).all()
                x = out[0, :, :, :3].clamp(0, 1)
                diffs.append(
                    np.abs(view(x.cpu().numpy()).astype(int) - expected).mean()
                )
                psnrs.append(
                    float(-10 * (x - gpu(d["rgb"][i]) / 255).square().mean().log10())
                )
            assert max(diffs) < 0.01 and abs(np.mean(psnrs) - stats["PSNR"]) < 0.001
            report[s + "/" + version] = dict(
                max_rgb_mae_255=max(diffs), psnr=np.mean(psnrs)
            )
            print(s, version, report[s + "/" + version])
        grid = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1)
        xy, _ = warp(d["c2w"], np.ones((H, W), "f"), 4, 4)
        assert np.max(abs(grid - xy)) < 0.001
        d["prob"] = d["prob"].astype("f")
        q, _, support = fuse(d, np.zeros_like(d["depth"]), 4, False, True)
        assert (support == 0).all() and np.array_equal(q, d["prob"][4])
    (Path("runs/v2") / "reload.json").write_text(json.dumps(report, indent=2))


def audit():
    root = Path("runs/v2")
    for s in START:
        dst = root / s
        orig = Path("runs", s, "plus")
        for name, val in read(dst / "fusion.json").items():
            y = np.load(dst / (name + ".npy"))
            assert y.shape == (20, H, W) and y.max() <= 2
            assert len(read(dst / (name + "_review.json"))) == 128
            assert np.allclose(
                val["budgets"]["10"], [0.1, val["entropy"], val["review"]]
            )
            if name in ("C", "D"):
                assert np.array_equal(y, np.load(orig / (name + ".npy")))
    result = read(root / "speed.json")
    ref = read(Path("runs/real.json"))
    old = read(Path("runs/sim/matches.json"))
    assert len(old) == 1440 and all(r["eligible"] for r in old)
    rows = read(root / "frame_scores.json")
    for m, k in [("full", "full"), ("four", "tiled")]:
        assert result["synthetic"][m]["equal_frames"] == 1440
        assert all(r[m] == ref[s][k] for s, r in result["real"].items())
        assert all(
            (a["clip"], a["frame"], a[k] >= 0.5) == (b["clip"], b["frame"], b["hit"])
            for a, b in zip(old, rows[m])
        )
    for m, records in rows.items():
        assert (
            len(records) == 1440
            and sum(r["hit"] for r in records) == result["synthetic"][m]["hits"]
        )
    cap = cv2.VideoCapture("runs/show/DriveAvatar.mp4")
    assert cap.get(cv2.CAP_PROP_FPS) == 15
    total = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (810, 1440, 3)
        total += 1
    cap.release()
    assert total == 1260
    print("PASS: predictions, review queues, detection parity, all 1260 demo frames")


if __name__ == "__main__":
    if "--audit-only" not in sys.argv:
        verify()
    if "--render-only" not in sys.argv:
        audit()
