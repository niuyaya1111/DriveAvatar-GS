"""CPU exercise: replay review queues against labels, with no writes or model downloads."""

from pathlib import Path
import argparse, zipfile, json
import numpy as np
from fusion import TEST, truth, tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", choices=["00", "02", "03", "05"], default="02")
    ap.add_argument(
        "--method",
        choices=["C", "D", "anchor", "soft", "surface", "guard", "edge", "both"],
        default="C",
    )
    ap.add_argument(
        "--top", type=int, default=128, choices=range(1, 129), metavar="1..128"
    )
    args = ap.parse_args()
    s = args.seq
    base = Path("runs/v2", s)
    with np.load(f"runs/{s}/street.npz") as d:
        ids = d["ids"][TEST].tolist()
    labels = np.load(base / (args.method + ".npy"))
    queue = json.loads((base / (args.method + "_review.json")).read_text())[: args.top]
    with zipfile.ZipFile("data/semantic.zip") as z:
        gt = np.array([truth(z, s, i) for i in ids])
    valid = gt != 255
    errors = (gt != labels) & valid
    table = np.stack([tiles(x) for x in errors])
    idx = [(ids.index(t["frame"]), t["y"] // 47 * 16 + t["x"] // 44) for t in queue]
    assert len(set(idx)) == len(idx)
    counts = [int(table[i, j]) for i, j in idx]
    for rank, (item, n) in enumerate(zip(queue[:8], counts), 1):
        print(
            f"#{rank} 帧 {item['frame']} 块左上 ({item['x']},{item['y']})  排序分 {item['score']:.1f}  错 {n} 像素"
        )
    hit = sum(counts) / errors.sum()
    print(f"{s} / {args.method} 复核 {len(queue)}/1280 块，{counts.count(0)} 块无错。")
    print(
        f"错分召回 {sum(counts)}/{errors.sum()} = {hit:.2%}；等量随机复核期望 {len(queue) / 1280:.2%}"
    )
    if len(queue) == 128:
        assert np.isclose(
            hit, json.loads((base / "fusion.json").read_text())[args.method]["review"]
        )


if __name__ == "__main__":
    main()
