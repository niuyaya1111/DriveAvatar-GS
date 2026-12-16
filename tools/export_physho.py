"""Read an external PhysHO experiment; export human-only posed splats to NPZ.

Run with PhysHO's Python, not DriveAvatar's Python. No training or source edits.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def arrays(**kwargs):
    return {k: v.detach().cpu().numpy() if torch.is_tensor(v) else v
            for k, v in kwargs.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--physho", type=Path, required=True)
    ap.add_argument("--experiment", type=Path, required=True)
    ap.add_argument("--profile", type=Path, required=True)
    ap.add_argument("--motion-file", type=Path, help="SMPL walking NPY; defaults to PhysHO novel_poses/walking.npy")
    ap.add_argument("--start", type=int, default=49)
    ap.add_argument("--stop", type=int, default=117)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--fps", "--source-fps", dest="source_fps", type=float, default=30,
                    help="Chosen walking playback rate; source NPY has no timestamps")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root, experiment, profile = (p.resolve() for p in
                                (args.physho, args.experiment, args.profile))
    dest = args.output.resolve()
    if dest.exists():
        raise FileExistsError(f"Choose a new export directory: {dest}")
    if not 0 <= args.start < args.stop or args.stride <= 0 or args.source_fps <= 0:
        raise ValueError("Invalid frame interval, stride or FPS")
    # All constructor/TensorBoard/profile side effects stay in this record dir.
    records = root / "logs/_records" / ("driveavatar_" + dest.name)
    if records.exists():
        raise FileExistsError(f"Choose a new export name; records exist: {records}")
    os.chdir(root)
    sys.path.insert(0, str(root))
    from solver import TGFitter
    from lib_render.gauspl_renderer import render_cam_pcl
    from lib_render.sh_utils import eval_sh
    from PIL import Image

    torch.set_num_threads(4)
    device = torch.device("cuda")
    fitter = TGFitter(str(records), str(profile), "human", device=device,
                      stage=1, NO_TB=True, LAMBDA_LPIPS=0.)
    if fitter.model_type != "smplh" or getattr(fitter, "W_REST_DIM", 0) != 0:
        raise ValueError("This bridge expects native SMPL-H with no additional bones")
    model_path, asset_path = experiment / "model.pth", experiment / "separated_asset.pt"
    model_hash, asset_hash = digest(model_path), digest(asset_path)
    asset = torch.load(asset_path, map_location=device, weights_only=False)
    signature = asset.get("signature", {})
    if signature.get("model", model_hash) != model_hash:
        raise ValueError("Separated display asset belongs to a different model.pth")
    profile_hash = digest(profile)
    if signature.get("profile", profile_hash) != profile_hash:
        raise ValueError("Use the frozen profile that created the display asset")
    model = fitter.load_saved_model(str(model_path)).requires_grad_(False)
    from walk_motion import walking
    motion_path = args.motion_file.resolve() if args.motion_file else root / "novel_poses/walking.npy"
    # A neutral preview camera; no original capture frames/throwing poses needed.
    pelvis = model.template.J_canonical[0, 0]
    base_trans = pelvis.new_tensor([0., 0., 2.8]) - pelvis
    pose, trans, root_offsets, motion = walking(model, motion_path,
        Path(fitter.template_model_path), args.start, args.stop, args.cycles,
        args.source_fps, base_trans)
    motion["sha256"] = digest(motion_path)
    human = asset["display_labels"] == 1
    if (not human.any() or not (asset["display_labels"] == 0).any()
            or not torch.all((asset["display_labels"] == 0) | human)):
        raise ValueError("Expected separated human=1 and object=0 labels")
    indices = asset["display_source_indices"][human]
    if len(asset["physical_object_mask"]) != model.N:
        raise ValueError("Asset/model topology mismatch")
    if indices.min() < 0 or indices.max() >= model.N:
        raise ValueError("Display source indices exceed model topology")
    # PhysHO explicitly separates display ownership from collision ownership.
    # Use display_labels to select appearance, never the MPM physical mask.
    scale, opacity = asset["scale"][human], asset["opacity"][human].flatten()
    sh = asset["shs"][human].reshape(int(human.sum()), -1, 3)
    if not all(torch.isfinite(x).all() for x in (scale, opacity, sh)):
        raise ValueError("Nonfinite static appearance attributes")
    degree = int(model.max_sph_order)
    if sh.shape[1] != (degree + 1) ** 2:
        raise ValueError("SH degree/coefficients mismatch")
    dest.mkdir(parents=True)
    height, width = 480, 270
    intr = np.array([[650., 0., 135.], [0., 650., 220.], [0., 0., 1.]], dtype=np.float32)
    ids = list(range(0, len(pose), args.stride))
    np.savez_compressed(dest / "motion.npz", pose=pose[ids].cpu().numpy(),
                        trans=trans[ids].cpu().numpy(), root_offsets=root_offsets[ids])
    stats, anchor = [], None
    with torch.inference_mode():
        for counter, f in enumerate(ids):
            xyz, frames, *_ = model(pose[f:f+1], trans[f:f+1], {}, degree,
                                    add_bones_strength=0.)
            xyz, frames = xyz[0, indices], frames[0, indices]
            # Same human LBS/display repair rule as PhysHO display_state. The
            # physical-object branch is intentionally never evaluated/exported.
            warp = frames @ asset["lbs_reference_frames_inverse"][human]
            residual = asset["reference_xyz"][human] + asset["offset"][human] - asset["lbs_reference_xyz"][human]
            xyz = xyz + torch.einsum("nij,nj->ni", warp, residual)
            frames = warp @ asset["frames"][human]
            if not (torch.isfinite(xyz).all() and torch.isfinite(frames).all()):
                raise ValueError(f"Nonfinite posed splats at source frame {f}")
            sv = torch.linalg.svdvals(frames * scale[:, None, :])
            if sv.min() <= 0 or (scale <= 0).any() or ((opacity < 0) | (opacity > 1)).any():
                raise ValueError("Invalid covariance/scales/opacities")
            if anchor is None:
                joints = model.template(pose[f:f+1])[2][0] + trans[f]
                # Camera assumed upright; one fixed source support estimate.
                # Retaining this anchor across time preserves captured root motion.
                anchor = torch.stack([joints[0, 0], torch.quantile(xyz[:, 1], .999), joints[0, 2]])
                dirs = torch.nn.functional.normalize(xyz, dim=-1)
                local = torch.nn.functional.normalize(torch.einsum("nji,nj->ni", frames, dirs), dim=-1)
                probe = torch.arange(0, len(xyz), max(1, len(xyz)//256), device=device)
                expected = eval_sh(degree, sh[probe].permute(0, 2, 1), local[probe])
                np.savez_compressed(dest / "static.npz", **arrays(
                    scale=scale, opacity=opacity, sh=sh, source_indices=indices,
                    anchor=anchor, probe_dirs=local[probe], probe_sh=sh[probe],
                    probe_expected=expected))
                rgb = render_cam_pcl(xyz, frames, scale, opacity[:, None], sh.flatten(1),
                                     height, width, torch.as_tensor(intr, device=device),
                                     active_sph_order=degree)["rgb"]
                Image.fromarray((rgb.permute(1, 2, 0).clamp(0, 1).cpu().numpy()*255).astype("uint8")).save(dest / "source_reference.png")
            np.savez_compressed(dest / f"frame_{counter:04d}.npz", **arrays(xyz=xyz, frames=frames))
            stats.append(dict(source_frame=f, min_axis=float(sv.min()),
                              max_axis=float(sv.max()),
                              bounds=torch.stack([xyz.min(0).values, xyz.max(0).values]).cpu().tolist()))
            print(f"export {counter+1}/{len(ids)} source={f}", flush=True)
    manifest = dict(version=1, asset="PhysHO personalized SMPL-H human",
                    experiment=str(experiment), profile=str(profile),
                    model_sha256=model_hash, asset_sha256=asset_hash,
                    profile_sha256=profile_hash, motion=motion,
                    human_gaussians=int(human.sum()), excluded_object_gaussians=int((~human).sum()),
                    source_frames=[args.start + f % (args.stop-args.start) for f in ids],
                    motion_frame_indices=ids, source_fps=args.source_fps, fps=args.source_fps/args.stride,
                    sh_degree=degree, coordinate_system="source camera: right/down/forward",
                    metric_scale=1., scale_basis="SMPL-H reconstruction units assumed meters; no rescaling",
                    anchor=anchor.cpu().tolist(), anchor_basis="first-frame pelvis XZ and human Y 99.9% quantile; upright-camera assumption",
                    source_preview=dict(width=width, height=height, K=intr.tolist()), stats=stats)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (records / "export.json").write_text(json.dumps(dict(output=str(dest), **manifest), indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("human_gaussians", "excluded_object_gaussians", "fps", "anchor")}), flush=True)


if __name__ == "__main__":
    main()
