"""Replay exported personalized SMPL-H Gaussians in existing KITTI scenes.

External PhysHO code/models are needed only during export, not during replay.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.cuda._wrapper import spherical_harmonics

from street import K, H, W, load, view
from sim import ground, box, unit, writer, SCENES


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


class PersonalizedActor:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "manifest.json").read_text())
        if self.meta["version"] != 1:
            raise ValueError("Unsupported avatar export version")
        if self.meta.get("motion", {}).get("type") != "walking":
            raise ValueError("Regenerate this avatar with the walking exporter; captured throwing replay is retired")
        with np.load(self.folder / "static.npz", allow_pickle=False) as static:
            self.scale, self.opacity, self.sh, self.anchor = (
                gpu(static[k]) for k in ("scale", "opacity", "sh", "anchor"))
            actual = spherical_harmonics(self.meta["sh_degree"], gpu(static["probe_dirs"]), gpu(static["probe_sh"]))
            self.sh_error = float((actual - gpu(static["probe_expected"])).abs().max())
            if self.sh_error > 1e-4:
                raise ValueError(f"SH convention mismatch: {self.sh_error}")
        self.eye = torch.eye(4, device="cuda")[None]
        with np.load(self.folder / "motion.npz", allow_pickle=False) as motion:
            self.root_offsets = motion["root_offsets"].copy()

    def posed(self, index):
        with np.load(self.folder / f"frame_{index:04d}.npz", allow_pickle=False) as frame:
            return gpu(frame["xyz"]), gpu(frame["frames"])

    def draw(self, index, intrinsic, width, height, rotation=None, foot=None, degree=None):
        xyz, frames = self.posed(index)
        if rotation is not None:
            r = gpu(rotation)
            xyz = (xyz - self.anchor) @ r.T + gpu(foot)
            frames = r[None] @ frames
        # Preserve LBS shear as well as anisotropy; converting frames to unit
        # quaternions would discard this information. gsplat accepts covariances.
        axes = frames * self.scale[:, None, :]
        covars = (axes @ axes.transpose(-1, -2)).contiguous()
        dirs = F.normalize(torch.einsum("nji,nj->ni", frames, F.normalize(xyz, dim=-1)), dim=-1)
        degree = self.meta["sh_degree"] if degree is None else degree
        rgb = (spherical_harmonics(degree, dirs, self.sh) + .5).clamp_min(0)
        out, alpha, _ = rasterization(
            xyz.contiguous(), None, None, self.opacity, rgb,
            self.eye, gpu(intrinsic)[None], width, height,
            covars=covars, render_mode="RGB+ED", near_plane=.2,
        )
        if not torch.isfinite(out).all() or not torch.isfinite(alpha).all():
            raise ValueError(f"Nonfinite render at frame {index}")
        return out[0].cpu().numpy(), alpha[0, :, :, 0].cpu().numpy()


def surface_rotation(co, yaw):
    ax, az, _ = co
    down = -unit(np.array([ax, -1., az]))
    right = unit(np.array([1., 0., 0.]) - down * down[0])
    forward = np.cross(right, down)
    t = np.deg2rad(yaw)
    spin = np.array([[np.cos(t), 0., np.sin(t)], [0., 1., 0.], [-np.sin(t), 0., np.cos(t)]])
    rotation = np.stack([right, down, forward], axis=1) @ spin
    assert np.allclose(rotation.T @ rotation, np.eye(3)) and np.linalg.det(rotation) > .999
    return rotation


def source_check(actor, dest):
    camera = actor.meta["source_preview"]
    out, alpha = actor.draw(0, camera["K"], camera["width"], camera["height"])
    rgb = view(out[:, :, :3] + (1 - alpha[..., None]))
    reference = cv2.cvtColor(cv2.imread(str(actor.folder / "source_reference.png")), cv2.COLOR_BGR2RGB)
    error = np.abs(rgb.astype(float) - reference.astype(float)) / 255.
    foreground = np.any(reference < 245, axis=-1) | (alpha > .05)
    cv2.imwrite(str(dest / "source_comparison.png"), cv2.cvtColor(np.hstack([reference, rgb]), cv2.COLOR_RGB2BGR))
    return dict(sh_max_error=actor.sh_error, source_render_mae=float(error.mean()),
                source_foreground_mae=float(error[foreground].mean()),
                source_render_p99=float(np.quantile(error, .99)),
                source_foreground_pixels=int(foreground.sum()),
                comparison="PhysHO rasterizer left, gsplat right; white background, same splats/camera")


def generate(actor, dest, scene_id, depth, yaw, degree, pixel=None):
    i, u, _ = SCENES[scene_id]
    if pixel is not None:
        u = pixel
    data = load(scene_id)
    scene = np.load(f"runs/{scene_id}/plus/views.npz")
    co = ground(data, i)
    rotation = surface_rotation(co, yaw)
    x = (u - K[0, 2]) * depth / K[0, 0]
    foot_start = np.array([x, co[0] * x + co[1] * depth + co[2], depth])
    bg = scene["rgb"][i] / 255.
    background_depth = cv2.medianBlur(scene["depth"][i], 5)
    background_alpha = scene["alpha"][i]
    scene.close()
    suffix = "" if pixel is None else f"_u{pixel:g}"
    folder = dest / f"{scene_id}_z{depth:g}_yaw{yaw:g}_sh{degree}{suffix}"
    folder.mkdir()
    stream = writer(folder / "rgb.mp4", fps=actor.meta["fps"])
    rows, masks = [], []
    for f, source_frame in enumerate(actor.meta["source_frames"]):
        foot = foot_start + rotation @ actor.root_offsets[f]
        out, a = actor.draw(f, K, W, H, rotation, foot, degree)
        front = (out[:, :, 3] < background_depth + .04) | (background_alpha < .55)
        full = a > .45
        visible = full & front
        if not full.any():
            raise ValueError(f"Empty actor: {folder.name}, frame {f}")
        image = view(bg * (1 - (a * front)[..., None]) + out[:, :, :3] * front[..., None])
        stream.send(np.ascontiguousarray(image))
        if f in (0, len(actor.meta["source_frames"]) // 2, len(actor.meta["source_frames"]) - 1):
            marked = image.copy()
            for mask, color in ((full, (230, 170, 30)), (visible, (20, 230, 120))):
                b = box(mask)
                if b:
                    cv2.rectangle(marked, (b[0], b[1]), (b[2]-1, b[3]-1), color, 1)
            cv2.imwrite(str(folder / f"frame_{f:04d}.png"), cv2.cvtColor(marked, cv2.COLOR_RGB2BGR))
        masks.append(np.stack([full, visible]))
        rows.append(dict(frame=f, source_frame=source_frame, target_anchor=foot.tolist(), full_box=box(full), box=box(visible),
                         full_pixels=int(full.sum()), visible_pixels=int(visible.sum()),
                         visible_fraction=float(visible.sum()/full.sum())))
    stream.close()
    masks = np.stack(masks)
    np.savez_compressed(folder / "mask.npz", masks=np.packbits(masks, axis=-1))
    metadata = dict(asset=actor.meta["asset"], avatar_model_sha256=actor.meta["model_sha256"],
                    scene=scene_id, background_frame=int(data["ids"][i]), intrinsics=K.tolist(),
                    c2w=data["c2w"][i].tolist(), fps=actor.meta["fps"], width=W, height=H,
                    motion=actor.meta["motion"],
                    human_only=True, sh_degree=degree, depth=depth, yaw_degrees=yaw, anchor_pixel=u,
                    source_to_target_rotation=rotation.tolist(), source_anchor=actor.meta["anchor"],
                    target_anchor=foot_start.tolist(), ground=co.tolist(),
                    composition="expected-depth foreground/background composition; not joint Gaussian sorting",
                    mask_channels=["full", "visible"], frames=rows)
    (folder / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    cap = cv2.VideoCapture(str(folder / "rgb.mp4"))
    count, ok = 0, True
    while True:
        success, frame = cap.read()
        if not success:
            break
        count += 1
        ok &= frame.shape[:2] == (H, W)
    cap.release()
    assert count == len(rows) and ok
    restored = np.unpackbits(np.load(folder / "mask.npz")["masks"], axis=-1)[..., :W].astype(bool)
    assert np.array_equal(masks, restored) and not np.any(restored[:, 1] & ~restored[:, 0])
    result = dict(clip=folder.name, decoded_frames=count,
                  visible_range=[min(r["visible_fraction"] for r in rows), max(r["visible_fraction"] for r in rows)],
                  median_full_pixels=float(np.median([r["full_pixels"] for r in rows])))
    print(result, flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--avatar", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--scenes", nargs="+", choices=list(SCENES), default=["00", "05"])
    ap.add_argument("--depths", nargs="+", type=float, default=[7., 10.4])
    ap.add_argument("--yaw", type=float, default=90.)
    ap.add_argument("--pixel", type=float, help="Horizontal anchor pixel; default is the original car-occlusion placement")
    ap.add_argument("--sh-degree", type=int, choices=[0, 1, 2, 3, 4], default=4)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    if any(z <= .5 for z in args.depths):
        raise ValueError("Depth must exceed 0.5 m")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    with torch.inference_mode():
        actor = PersonalizedActor(args.avatar)
        if args.sh_degree > actor.meta["sh_degree"]:
            raise ValueError("Requested SH degree exceeds export degree")
        report = source_check(actor, args.output)
        report["clips"] = [generate(actor, args.output, s, z, args.yaw, args.sh_degree, args.pixel)
                           for s in args.scenes for z in args.depths]
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
