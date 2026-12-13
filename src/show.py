"""Render a narrated-by-captions 84 second tour from the saved experiment, no GUI."""

from street import np, cv2, Path, json, load, TEST, view
from fusion import truth, warp
from sim import writer, ROOT
from PIL import Image, ImageDraw, ImageFont
import zipfile

DEST = Path("runs/show")
DEST.mkdir(exist_ok=True)
FONTS = {}


def read(p):
    return json.loads(p.read_text())


def font(size):
    if size not in FONTS:
        FONTS[size] = ImageFont.truetype(
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size, index=2
        )
    return FONTS[size]


def canvas(title, sub):
    im = Image.new("RGB", (1440, 810), "#0b1722")
    dr = ImageDraw.Draw(im)
    dr.text(
        (38, 21),
        "DRIVEAVATAR  /  GS     +     KITTI-360                                    深圳大学 · 个人研究原型",
        font=font(19),
        fill="#65dac5",
    )
    dr.text((38, 58), title, font=font(37), fill="#f3fbff")
    dr.text((38, 744), sub, font=font(23), fill="#b9ceda")
    return im


def tile(im, idx, label, img):
    x = 36 + idx % 2 * 694
    y = 145 + idx // 2 * 286
    ImageDraw.Draw(im).text((x, y), label, font=font(22), fill="#d1e9f4")
    pic = Image.fromarray(np.ascontiguousarray(img))
    pic.thumbnail((666, 224), Image.Resampling.LANCZOS)
    im.paste(pic, (x + (666 - pic.width) // 2, y + 44 + (224 - pic.height) // 2))


def color(z):
    return cv2.applyColorMap(
        view(np.where(z > 0, 5 / z.clip(1), 0)), cv2.COLORMAP_TURBO
    )[:, :, ::-1]


def overlay(img, y):
    return np.uint8(
        np.where(
            (y < 2)[..., None],
            img * 0.48
            + np.array([[21, 208, 179], [238, 143, 59], [0, 0, 0]])[y.clip(0, 2)]
            * 0.52,
            img,
        )
    )


def save(im, name):
    im.save(DEST / (name + ".jpg"), quality=94)


def scene(s, video, zf):
    d = load(s)
    root = Path("runs", s)
    a = dict(np.load(root / "base/views.npz"))
    b = dict(np.load(root / "plus/views.npz"))
    scores = [read(root / v / "scores.json") for v in ["base", "plus"]]
    label = [np.load(root / "plus" / f"{v}.npy") for v in ["A", "C"]]
    queue = read(root / "plus/review.json")
    for k, i in enumerate(TEST):
        rgb = d["rgb"][i]
        fid = str(d["ids"][i])
        im = canvas(
            f"01    给定位姿的双目重建     /     路段 {s} · 留出帧 {fid}",
            "每 5 个时刻留出 1 个，双目均不参与建图。右下图越亮，最终版与原图的颜色差异越大。",
        )
        tile(im, 0, "留出左目  /  真实参考", rgb)
        for j, (v, name) in enumerate(
            [(a, "基础版 · 14 万高斯"), (b, "改进版 · 38 万高斯")]
        ):
            tile(
                im,
                j + 1,
                f"{name}    {scores[j]['per_frame'][fid][0]:.2f} dB",
                v["rgb"][i],
            )
        err = np.abs(rgb.astype(float) - b["rgb"][i]).mean(-1)
        tile(
            im,
            3,
            "绝对误差  /  放大 4 倍",
            cv2.applyColorMap(view(err * 4 / 255), cv2.COLORMAP_INFERNO)[:, :, ::-1],
        )
        if k == 6:
            save(im, "reconstruction_" + s)
        if fid == "49" and s == "03":
            save(im, "failure")
        for _ in range(6):
            video.send(np.asarray(im).copy())
    for k, i in enumerate(TEST):
        rgb = d["rgb"][i]
        fid = int(d["ids"][i])
        gt = truth(zf, s, fid)
        im = canvas(
            f"02    道路与人行道标注     /     路段 {s} · 帧 {fid}",
            "青色为道路，橙色为人行道。右下红色为有效区域错分，黄框为预先选出的复核图块。",
        )
        tile(im, 0, "单帧 SegFormer", overlay(rgb, label[0][k]))
        tile(im, 1, "3DGS 深度 + 邻帧概率", overlay(rgb, label[1][k]))
        tile(im, 2, "KITTI-360 参考标注", overlay(rgb, gt))
        inspect = (rgb * 0.6).astype("uint8")
        inspect[(label[1][k] != gt) & (gt != 255)] = [255, 82, 75]
        for item in queue:
            if item["frame"] == fid:
                x, y = item["x"], item["y"]
                cv2.rectangle(inspect, (x, y), (x + 43, y + 46), (255, 216, 70), 1)
        tile(im, 3, "错分与复核队列", inspect)
        if k == 6:
            save(im, "review_" + s)
        for _ in range(3):
            video.send(np.asarray(im).copy())
    i = 34
    im = canvas(
        "几何检查    /    左目、双目深度、邻帧重投影与高斯深度",
        "暖色为近处，深蓝为远处或无效。重投影采用目标深度反向采样，遮挡和运动区域会出现残差。",
    )
    xy, _ = warp(d["c2w"], d["depth"][i], i, i + 1)
    warped = cv2.remap(d["rgb"][i + 1], xy, None, cv2.INTER_LINEAR)
    warped[d["depth"][i] == 0] = 0
    for j, (t, v) in enumerate(
        [
            ("目标图像", d["rgb"][i]),
            ("双目 SGBM 深度", color(d["depth"][i])),
            ("邻帧投回目标视角", warped),
            ("高斯期望深度", color(b["depth"][i])),
        ]
    ):
        tile(im, j, t, v)
    save(im, "geometry_" + s)


def clip(path, video):
    meta = read(path / "meta.json")
    preds = read(path / "pred.json")
    masks = np.unpackbits(np.load(path / "mask.npz")["masks"], axis=-1).astype(bool)
    cap = cv2.VideoCapture(str(path / "rgb.mp4"))
    for f, (full, vis), pred in zip(meta["frames"], masks, preds):
        ok, frame = cap.read()
        assert ok
        rgb = frame[:, :, ::-1].copy()
        im = canvas(
            f"03    车后行人压力测试    /    路段 {meta['scene']} · {meta['speed']} m/s · 可见 {f['visible']:.0%}",
            "青色为可见区域，橙色为被遮挡部分。黄框为检测候选。人体：CesiumMan © 2017 Cesium，CC BY 4.0，已改色。",
        )
        tile(im, 0, "3DGS 背景 + 骨骼驱动人体高斯", rgb)
        mask = (rgb * 0.4).astype("uint8")
        mask[full] = [249, 143, 57]
        mask[vis] = [80, 240, 209]
        x, y, r, t = f["full_box"]
        cx = (x + r) // 2
        tile(
            im,
            1,
            "人体局部 · 完整和可见掩码",
            cv2.resize(
                mask[52:172, cx - 130 : cx + 130],
                (468, 216),
                interpolation=cv2.INTER_NEAREST,
            ),
        )
        for j, name in enumerate(["full", "tiled"]):
            a = rgb.copy()
            for x, y, r, t, p in pred[name]:
                cv2.rectangle(a, (int(x), int(y)), (int(r), int(t)), (255, 210, 58), 2)
            tile(im, 2 + j, ["整图推理", "固定 4 个重叠窗口 + NMS"][j], a)
        if f["frame"] in [18, 45]:
            save(im, "actor_" + path.name + "_" + str(f["frame"]))
        video.send(np.asarray(im).copy())
    cap.release()


if __name__ == "__main__":
    video = writer(DEST / "DriveAvatar.mp4", 1440, 810, 15)
    with zipfile.ZipFile("data/semantic.zip") as zf:
        for s in ["00", "03", "05"]:
            scene(s, video, zf)
    for s in ["00", "05"]:
        for t in ["0", "0.4", "0.8"]:
            for v in ["1.1", "1.65"]:
                clip(ROOT / f"{s}_t{t}_v{v}_p-0.38", video)
    video.close()
