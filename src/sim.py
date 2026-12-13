"""Fixed-camera occlusion experiment using metric 3DGS depth and a skinned splat actor."""

from street import H, W, K, RAYS, load, np, cv2, json, Path, torch, view
from fit import gpu, rasterization
from body import Body
from itertools import product
import imageio_ffmpeg as ff
import sys

FPS = 15
LENGTH = 60
# (local camera, start pixel, optical depth). Walk toward image left.
SCENES = {"00": (60, 474, 10.4), "05": (72, 526, 9.2)}
ROOT = Path("runs/sim")


def ground(d, i):
    z = d["depth"][i]
    m = (d["prob"][i, :, :, 0] > 0.8) & (z > 4) & (z < 16)
    xyz = RAYS[m] * z[m, None]
    a = np.c_[xyz[:, 0], xyz[:, 2], np.ones(len(xyz))]
    keep = np.ones(len(a), bool)
    for _ in range(4):
        co = np.linalg.lstsq(a[keep], xyz[keep, 1], rcond=None)[0]
        keep = np.abs(a @ co - xyz[:, 1]) < 0.13
    return co


def writer(path, w=W, h=H, fps=FPS):
    stream = ff.write_frames(
        str(path),
        (w, h),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_log_level="error",
        output_params=["-threads", "2"],
    )
    stream.send(None)
    return stream


def box(m):
    y, x = np.where(m)
    return (
        [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]
        if len(x)
        else None
    )


def unit(v):
    return v / np.linalg.norm(v)


class Actor:
    def __init__(self):
        self.b = Body()
        self.cache = {}
        n = len(self.b.colors)
        self.rot = gpu(np.tile([1, 0, 0, 0], (n, 1)))
        self.rad = gpu(np.full((n, 3), 0.009))
        self.opacity = gpu(np.full(n, 0.92))
        self.K = gpu(K)[None]
        self.eye = torch.eye(4, device="cuda")[None]

    def draw(self, phase, foot, axes):
        if phase not in self.cache:
            p = self.b.points(phase)
            # Tint the public texture to separate trousers and jacket from the road.
            tint = np.where(
                (p[:, 1] < 0.88)[:, None], [0.19, 0.24, 0.32], [0.94, 0.49, 0.21]
            )
            tint[p[:, 1] > 1.51] = [0.85, 0.68, 0.55]
            self.cache[phase] = (gpu(p), gpu(self.b.colors * tint))
        p, c = self.cache[phase]
        xyz = p @ gpu(axes.T) + gpu(foot)
        out, a, _ = rasterization(
            xyz,
            self.rot,
            self.rad,
            self.opacity,
            c,
            self.eye,
            self.K,
            W,
            H,
            render_mode="RGB+ED",
            near_plane=0.2,
        )
        return out[0].cpu().numpy(), a[0, :, :, 0].cpu().numpy()


def generate(s, actor, delay, speed, slope, scene, d, save=True):
    i, u, z0 = SCENES[s]
    x0 = (u - K[0, 2]) * z0 / K[0, 0]
    ax, az, b = ground(d, i)
    up = unit(np.array([ax, -1, az]))
    forward = unit(np.array([-1, -ax + slope * az, slope]))
    axes = np.stack([np.cross(up, forward), up, forward], 1)
    name = f"{s}_t{delay}_v{speed}_p{slope}"
    dest = ROOT / name
    bg = scene["rgb"][i] / 255.0
    # The RGB and the occluding depth come from the same background model.
    z = cv2.medianBlur(scene["depth"][i], 5)
    if save:
        dest.mkdir(exist_ok=True, parents=True)
        stream = writer(dest / "rgb.mp4")
    frames = []
    masks = []
    for f in range(LENGTH):
        distance = max(0, f / FPS - delay) * speed
        foot = np.array([x0, ax * x0 + az * z0 + b, z0]) + distance * forward
        out, a = actor.draw(round(distance / 1.35 * actor.b.period, 5), foot, axes)
        front = (out[:, :, 3] < z + 0.04) | (scene["alpha"][i] < 0.55)
        full = a > 0.45
        vis = full & front
        alpha = a * front
        image = view(bg * (1 - alpha[..., None]) + out[:, :, :3] * front[..., None])
        assert full.any() and not np.any(vis & ~full)
        frames.append(
            dict(
                frame=f,
                foot=foot.tolist(),
                distance=float(np.linalg.norm(foot)),
                visible=float(vis.sum() / full.sum()),
                box=box(vis),
                full_box=box(full),
                id=1,
            )
        )
        masks.append(np.stack([full, vis]))
        if save:
            stream.send(np.ascontiguousarray(image))
    if save:
        stream.close()
        np.savez_compressed(dest / "mask.npz", masks=np.packbits(masks, axis=-1))
        meta = dict(
            scene=s,
            frame=int(d["ids"][i]),
            fps=FPS,
            seed=2026,
            asset="CesiumMan",
            delay=delay,
            speed=speed,
            slope=slope,
            ground=[ax, az, b],
            intrinsics=K.tolist(),
            c2w=d["c2w"][i].tolist(),
            frames=frames,
        )
        (dest / "meta.json").write_text(json.dumps(meta))
    print(name, np.round([r["visible"] for r in frames[::6]], 2), frames[-1]["box"])


if __name__ == "__main__":
    with torch.inference_mode():
        actor = Actor()
        for s in SCENES:
            d = load(s)
            scene = dict(np.load(f"runs/{s}/plus/views.npz"))
            configs = product([0, 0.4, 0.8], [1.1, 1.65], [0.0, -0.38])
            if "probe" in sys.argv:
                configs = [(0, 1.1, 0.0)]
            for args in configs:
                generate(s, actor, *args, scene, d, save="probe" not in sys.argv)
