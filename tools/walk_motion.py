"""Adapt the local SMPL walking asset to SMPL-H and estimate its root path."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def walking(model, path, model_path, start, stop, cycles, fps, base_trans):
    raw = np.load(path, allow_pickle=False)
    if raw.ndim != 2 or raw.shape[1] != 72 or not np.isfinite(raw).all():
        raise ValueError("Expected finite SMPL walking axis angles [T,72]")
    if not 0 <= start < stop <= len(raw) or stop-start < 20 or cycles < 1:
        raise ValueError("Invalid walking cycle interval/repetitions")
    src = raw[start:stop].reshape(-1, 24, 3)
    n = len(src)
    p = np.zeros((n, 52, 3), dtype=np.float32)
    # SMPL and SMPL-H share pelvis + body joints 1..21 (including wrists).
    # SMPL terminal hand joints 22/23 are not SMPL-H finger articulations.
    p[:, 1:22] = gaussian_filter1d(src[:, 1:22], .85, axis=0, mode="wrap")
    # Remove low-frequency source heading changes, retain small pelvic sway.
    original = Rotation.from_rotvec(src[:, 0]).as_matrix()
    relative = Rotation.from_matrix(original[0].T @ original).as_rotvec()
    sway = relative - gaussian_filter1d(relative, 8., axis=0, mode="nearest")
    sway = gaussian_filter1d(sway, 1., axis=0, mode="wrap")
    p[:, 0] = Rotation.from_matrix(
        Rotation.from_rotvec([np.pi, 0., 0.]).as_matrix() @ Rotation.from_rotvec(sway).as_matrix()
    ).as_rotvec()
    with np.load(model_path, allow_pickle=False) as smplh:
        p[:, 22:37] = .65 * smplh["hands_meanl"].reshape(15, 3)
        p[:, 37:52] = .65 * smplh["hands_meanr"].reshape(15, 3)
    p = np.tile(p, (cycles, 1, 1))
    device = base_trans.device
    pose = torch.as_tensor(p, device=device)
    layer = model.template._template_layer
    feet = [layer.lbs_weights[:, ids].sum(-1) > .65 for ids in ((7, 10), (8, 11))]
    if min(int(mask.sum()) for mask in feet) < 20:
        raise ValueError("Insufficient foot vertices")
    support, heights = [], []
    # A shaped SMPL-H mesh supplies foot support, not the throwing trajectory.
    with torch.inference_mode():
        for begin in range(0, len(pose), 12):
            rot = torch.as_tensor(Rotation.from_rotvec(p[begin:begin+12].reshape(-1, 3))
                                  .as_matrix().reshape(-1, 52, 3, 3), device=device, dtype=torch.float32)
            mesh = layer(betas=model.template.init_beta.reshape(1, -1).expand(len(rot), -1),
                         global_orient=rot[:, 0], body_pose=rot[:, 1:22],
                         left_hand_pose=rot[:, 22:37], right_hand_pose=rot[:, 37:52]).vertices
            points, y = [], []
            for mask in feet:
                foot = mesh[:, mask]
                floor = torch.quantile(foot[:, :, 1], .98, dim=1)
                # A rolling heel/toe support patch, rather than ankle locking.
                weight = torch.softmax(foot[:, :, 1] / .012, dim=1)
                points.append((foot * weight[:, :, None]).sum(1))
                y.append(floor)
            support.append(torch.stack(points, 1).cpu().numpy())
            heights.append(torch.stack(y, 1).cpu().numpy())
    foot = np.concatenate(support)
    y = np.concatenate(heights)
    delta = foot - np.roll(foot, 1, axis=0)
    mid_y = (y + np.roll(y, 1, axis=0)) * .5
    # The stance sole moves backward (+camera Z) relative to the pelvis.
    # Height alone cancels the stride when both feet are near the floor.
    score = delta[:, :, 2] / .006 + (mid_y-mid_y.max(1, keepdims=True)) / .06
    weight = np.exp(score-score.max(1, keepdims=True))
    weight /= weight.sum(1, keepdims=True)
    step = -(delta[:, :, [0, 2]] * weight[:, :, None]).sum(1)
    root = np.zeros((len(pose), 3), dtype=np.float32)
    root[1:, [0, 2]] = np.cumsum(step[1:], axis=0)
    # Maintain the lowest sole at one ground plane while retaining natural bob.
    trans = base_trans[None].repeat(len(pose), 1)
    trans[:, 1] += torch.as_tensor(y[0].max()-y.max(1), device=device)
    velocity = (np.diff(foot[:, :, [0, 2]], axis=0) + np.diff(root[:, [0, 2]], axis=0)[:, None]) * fps
    confident = weight[1:].max(1) > .85
    stance_speed = np.linalg.norm(velocity, axis=-1)[np.arange(len(velocity)), weight[1:].argmax(1)]
    report = dict(type="walking", source=str(path), source_shape=list(raw.shape),
                  source_interval=[start, stop], cycles=cycles, fps=fps,
                  fps_basis="chosen playback rate; source NPY contains no timestamp metadata",
                  mapping="SMPL joints 1..21 to SMPL-H 1..21; root stabilized; fingers 0.65 model hand mean",
                  cycle_frames=n, seconds=len(pose)/fps,
                  root_path_method="backward sole velocity plus height for stance selection; no captured throwing translation",
                  root_distance=float(np.linalg.norm(np.diff(root[:, [0, 2]], axis=0), axis=1).sum()),
                  mean_speed=float(np.linalg.norm(np.diff(root[:, [0, 2]], axis=0), axis=1).mean()*fps),
                  root_end=root[-1].tolist(), confident_contact_frames=int(confident.sum()),
                  forward_net_speed=float(-root[-1, 2] / ((len(root)-1)/fps)),
                  stance_mesh_speed_median=float(np.median(stance_speed[confident])) if confident.any() else None,
                  stance_mesh_speed_p95=float(np.quantile(stance_speed[confident], .95)) if confident.any() else None,
                  ground_height_range=float(np.ptp(y.max(1)+(trans[:, 1]-base_trans[1]).cpu().numpy())))
    if (report["mean_speed"] < .35 or report["mean_speed"] > 2.5
            or report["forward_net_speed"] < .35):
        raise ValueError(f"Implausible walking root trajectory: {report}")
    return pose, trans, root, report
