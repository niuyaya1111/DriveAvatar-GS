"""Regenerate the two portfolio panels from the saved measurements."""

from show import canvas, tile, overlay, font, ImageDraw, read
from street import load, Path, TEST, np, cv2
from fusion import truth
import zipfile

root = Path("runs/v2")


def charts():
    im = canvas(
        "复核预算与遮挡：模型在哪些地方值得信任？",
        "左：03、05 分段计算后取均值，同一份 C 错分图。右：24 段视频按片段等权，横轴为可见比例。",
    )
    dr = ImageDraw.Draw(im)
    mint, blue, gray, white = "#60e4c5", "#ffb66f", "#8fa9c0", "#eef8ff"

    def label(x, y, t, size=20, col=white, anchor="la"):
        dr.text((x, y), t, font=font(size), fill=col, anchor=anchor)

    a = np.mean(
        [
            list(read(root / s / "fusion.json")["C"]["budgets"].values())
            for s in ("03", "05")
        ],
        0,
    )
    b = read(Path("runs/sim/detection.json"))
    label(42, 142, "01    只看 10% 图块，能找到多少错误？", 26)
    label(750, 142, "02    行人可见多少时，分块才有用？", 26)
    for left in [94, 800]:
        for j in range(5):
            y = 600 - 85 * j
            dr.line((left, y, left + 545, y), fill="#314457", width=2)
            label(left - 12, y, str(j * 25) + "%", 16, gray, "rm")
    for pos, col, t in [
        (94, mint, "融合熵 + 分歧"),
        (320, blue, "单帧熵"),
        (500, gray, "随机期望"),
        (800, mint, "四窗口"),
        (1030, blue, "整图"),
    ]:
        dr.ellipse((pos, 208, pos + 12, 220), fill=col)
        label(pos + 21, 213, t, 19, col, "lm")
    for x in [0, 10, 20, 30, 40, 50]:
        label(94 + 10.9 * x, 627, str(x) + "%", 17, gray, "mm")
    for idx, col in [(0, gray), (1, blue), (2, mint)]:
        pts = [(94, 600)] + [
            (int(94 + 1090 * r[0]), int(600 - 340 * r[idx])) for r in a
        ]
        dr.line(pts, fill=col, width=4)
        for x, y in pts[1:]:
            dr.ellipse((x - 4, y - 4, x + 4, y + 4), fill=col)
    label(210, 397, f"{a[2, 2]:.2%}", 22, mint, "mm")
    label(365, 686, "复核比例  →  错分像素召回", 21, white, "mm")
    for j, k in enumerate(["0-30", "30-70", "70-100"]):
        x = 890 + j * 182
        for i, col in enumerate([blue, mint]):
            v = b[k]["macro"][i]
            l = x - 51 + 55 * i
            y = 600 - round(340 * v)
            dr.rectangle((l, y, l + 45, 600), fill=col)
            label(l + 22, y - 16, f"{v:.1%}", 16, col, "mm")
        label(x, 627, k + "%", 18, white, "mm")
        label(x, 656, str(b[k]["n_frames"]) + " 帧", 17, gray, "mm")
    label(1070, 697, "可见比例  →  行人召回", 21, white, "mm")
    im.save(root / "curves.png")


def example():
    s = "02"
    d = load(s)
    queue = read(root / s / "C_review.json")
    item = queue[0]
    fid = item["frame"]
    k = np.flatnonzero(d["ids"][TEST] == fid)[0]
    rgb = d["rgb"][TEST[k]]
    with zipfile.ZipFile("data/semantic.zip") as z:
        gt = truth(z, s, fid)
    pred = np.load(root / s / "C.npy")[k]
    anchor = np.load(root / s / "anchor.npy")[k]
    im = canvas(
        f"复核队列第一项    /    02 路段 · 帧 {fid}",
        "青：道路    橙：人行道    红：C 错分像素    黄框：模型选出的最高优先级图块。灰暗区域仅作背景。",
    )
    tile(im, 0, "参考标注  /  仅用于评测", overlay(rgb, gt))
    tile(im, 1, "C  /  深度一致性检查", overlay(rgb, pred))
    tile(im, 2, "anchor  /  前两类差距不足时保留单帧", overlay(rgb, anchor))
    err = (pred != gt) & (gt != 255)
    mask = (rgb * 0.45).astype("uint8")
    mask[err] = [255, 73, 73]
    x, y = item["x"], item["y"]
    cv2.rectangle(mask, (x, y), (x + 43, y + 46), (255, 222, 66), 2)
    crop = np.s_[y : y + 47, x : x + 44]
    valid = int((gt[crop] != 255).sum())
    label = f"优先块 ({x}, {y})  /  有效 {valid} 像素，错分 {err[crop].sum()}"
    print(fid, label)
    tile(im, 3, label, mask)
    im.save(root / "example.png")


if __name__ == "__main__":
    charts()
    example()
