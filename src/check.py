"""Cross-check generated annotations and compute detection diagnostics."""

import json, numpy as np
from sim import ROOT, W, H, box
from detect import summarize, IOU


def read(p):
    return json.loads(p.read_text())


def main():
    rows = read(ROOT / "matches.json")
    assert len(rows) == 1440
    index = {(r["clip"], r["frame"]): r for r in rows}
    assert len(index) == 1440
    extra = np.zeros(2)
    n = 0
    for p in sorted(ROOT.glob("*/meta.json")):
        path = p.parent
        meta = read(p)
        masks = np.unpackbits(np.load(path / "mask.npz")["masks"], axis=-1).astype(bool)
        pred = read(path / "pred.json")
        assert masks.shape == (60, 2, H, W) and len(meta["frames"]) == len(pred) == 60
        for f, (full, vis), out in zip(meta["frames"], masks, pred):
            assert not (vis & ~full).any() and full.any()
            assert box(vis) == f["box"] and box(full) == f["full_box"]
            assert abs(f["visible"] - vis.sum() / full.sum()) < 1e-8
            r = index[path.name, f["frame"]]
            if r["eligible"]:
                n += 1
                extra += [len(out[k]) - int(r[k] >= IOU) for k in ["full", "tiled"]]
    stats = read(ROOT / "detection.json")
    stats["unmatched_per_frame"] = (extra / n).tolist()
    for s in ["00", "05"]:
        stats[s] = summarize([r for r in rows if r["clip"].startswith(s)])
    (ROOT / "audit.json").write_text(json.dumps(stats, indent=2))
    print(n, stats["all"], stats["unmatched_per_frame"])
    for s in ["00", "03", "05"]:
        from pathlib import Path

        root = Path("runs", s)
        for version in ["base", "dense", "plus"]:
            a = read(root / version / "scores.json")
            assert (
                len(a["per_frame"]) == 20
                and np.isfinite(list(a["per_frame"].values())).all()
            )
        assert len(read(root / "plus/review.json")) == 128
    print("9 runs / 180 held-out render scores / 384 review items / 1440 mask pairs OK")


if __name__ == "__main__":
    main()
