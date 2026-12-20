"""Moving camera replay of the 00 parked-car crossing, with joint splat sorting."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from gsplat.cuda._wrapper import quat_scale_to_covar_preci
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

from occlusion import overlaps
from physho_avatar import PersonalizedActor, gpu
from street import K, W, H
from speed import fast, ssdlite320_mobilenet_v3_large

OUT = Path('runs/drive/00')
PLACEMENT = Path('runs/personalized/walk_v5_clearance/00_z7_yaw90_sh4/meta.json')
AVATAR = Path('runs/avatars/personal_walk_v3')
FPS = 30


def cameras(poses, seconds):
    # Follow the measured trajectory, retimed for a scripted yield to a pedestrian.
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1))]
    brake, stop = 2.6, 6.0
    speed = arc[-1] / ((brake + stop) / 2)
    t = np.minimum(seconds, stop)
    distance = speed * (t - np.maximum(t - brake, 0)**2 / (2 * (stop - brake)))
    distance = distance.clip(0, arc[-1])
    path = np.tile(np.eye(4), (len(t), 1, 1))
    path[:, :3, 3] = CubicSpline(arc, poses[:, :3, 3])(distance)
    path[:, :3, :3] = RotationSpline(arc, Rotation.from_matrix(poses[:, :3, :3]))(distance).as_matrix()
    return path, 3.6 * np.gradient(distance, seconds)


def crossing(actor, meta):
    n = meta['motion']['cycle_frames']
    anchors = np.array([r['target_anchor'] for r in meta['frames']])
    turn = np.array(meta['source_to_target_rotation'])
    step = anchors[n] - anchors[0]
    if not np.allclose(anchors[n:2*n] - anchors[:n], step, atol=1e-5):
        raise ValueError('Expected repeated gait with constant stride')
    feet = np.vstack([anchors[:n] + j * step for j in range(4)])
    poses = [actor.posed(i) for i in range(n)]
    local = torch.stack([xyz - actor.anchor for xyz, _ in poses]) @ gpu(turn.T)
    bounds = np.quantile(local[:, :, [0, 2]].cpu().numpy(), [.005, .995], axis=1).transpose(1, 0, 2)
    plan = meta['placement']
    if overlaps(feet, np.tile(bounds, (4, 1, 1)), plan['vehicle_proxies'], plan['clearance_m']).any():
        raise ValueError('Extended walk intersects a parked car')
    return feet, turn, poses


def contact_shadows(actor, poses, turn):
    """Cache two sole footprints and a softer ambient lobe in world space."""
    centers, opacity = [], []
    for xyz, _ in poses:
        local = (xyz - actor.anchor).cpu().numpy()
        soles = local[local[:, 1] > -.11]
        # Use two clusters in the support plane; no mesh joint labels are required.
        xz = soles[:, [0, 2]]
        pair = xz[[xz[:, 0].argmin(), xz[:, 0].argmax()]]
        for _ in range(6):
            ids = np.linalg.norm(xz[:, None] - pair, axis=-1).argmin(1)
            pair = np.stack([xz[ids == j].mean(0) for j in range(2)])
        height = np.array([np.quantile(soles[ids == j, 1], .95) for j in range(2)])
        points = np.insert(np.vstack([pair, [0., 0.]]), 1, -.035, axis=1)
        centers.append(points @ turn.T)
        opacity.append(np.r_[.58 * np.exp(np.clip(height, -.1, 0) / .06), .35])
    scales = np.array([[.10, .012, .17], [.10, .012, .17], [.24, .019, .42]])
    cov = turn @ np.array([np.diag(s**2) for s in scales]) @ turn.T
    return gpu(np.stack(centers)), gpu(np.stack(opacity)), gpu(cov)


class Scene:
    def __init__(self, actor, poses, turn):
        xyz, q, scale, opacity, color = torch.load('runs/00/plus/model.pt', map_location='cuda', weights_only=True)
        cov, _ = quat_scale_to_covar_preci(q, scale.exp(), compute_preci=False)
        self.xyz, self.cov, self.rgb = xyz, cov, color.sigmoid()
        self.opacity = torch.cat([opacity.sigmoid(), actor.opacity])
        self.shadow, self.strength, self.foot_cov = contact_shadows(actor, poses, turn)
        self.black = gpu(np.zeros((3, 3)))
        self.actor = actor
        self.intr = gpu(K * np.array([[2], [2], [1]]))[None]
        self.sky = gpu([[.55, .58, .60]])

    def render(self, camera, pose, turn, foot, phase):
        # SH directions require the current camera frame. Sort both sets in that frame.
        view = gpu(np.linalg.inv(camera))
        r = view[:3, :3]
        xyz, cov, rgb = self.actor.gaussians(pose, r @ gpu(turn), r @ gpu(foot) + view[:3, 3])
        # Keep the static scene in world coordinates; only transform the person back.
        means = torch.cat([self.xyz, (xyz - view[:3, 3]) @ r, gpu(foot) + self.shadow[phase]])
        covars = torch.cat([self.cov, r.T @ cov @ r, self.foot_cov])
        image, _, _ = rasterization(
            means, None, None, torch.cat([self.opacity, self.strength[phase]]),
            torch.cat([self.rgb, .85 * rgb, self.black]), view[None], self.intr, 2*W, 2*H, covars=covars,
            near_plane=.3, far_plane=240., backgrounds=self.sky, packed=False)
        return (image[0].clamp(0, 1) * 255).byte().cpu().numpy()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--avatar', type=Path, default=AVATAR)
    parser.add_argument('--placement', type=Path, default=PLACEMENT)
    args = parser.parse_args()
    actor = PersonalizedActor(args.avatar)
    meta = json.loads(args.placement.read_text())
    if (meta['scene'] != '00' or meta['fps'] != FPS or
            actor.meta['model_sha256'] != meta['avatar_model_sha256'] or
            actor.meta['motion']['sha256'] != meta['motion']['sha256']):
        raise ValueError('Expected matching 30 fps scene 00 placement, avatar and gait')
    OUT.mkdir(parents=True, exist_ok=True)
    feet, turn, poses = crossing(actor, meta)
    with np.load('runs/00/street.npz') as data:
        ref = np.flatnonzero(data['ids'] == meta['background_frame']).item()
        track = data['c2w'][ref-15:ref+6]
    reference = np.array(meta['c2w'])
    if len(track) != 21 or not np.allclose(track[15], reference):
        raise ValueError('Insufficient camera track or mismatched reference view')
    cams, speeds = cameras(track, np.arange(len(feet))/FPS)
    rot = reference[:3, :3] @ turn
    scene = Scene(actor, poses, rot)
    world = feet @ reference[:3, :3].T + reference[:3, 3]
    def draw(i):
        return scene.render(cams[i], poses[i % len(poses)], rot, world[i], i % len(poses))
    draw(0)
    start = time.perf_counter()
    frames = np.stack([draw(i) for i in range(len(feet))])
    render_ms = (time.perf_counter() - start)*1000/len(feet)
    print('joint render ms', render_ms, flush=True)
    np.save(OUT/'rgb.npy', frames)
    sheet = np.vstack([cv2.resize(im, (W,H), interpolation=cv2.INTER_AREA) for im in frames[::40]])
    cv2.imwrite(str(OUT/'sheet.jpg'), sheet[:, :, ::-1])
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load('weights/ssd.pth', map_location='cpu', weights_only=True))
    model.cuda().eval()
    def detect(batch):
        return fast(model, [cv2.resize(im, (W,H), interpolation=cv2.INTER_AREA) for im in batch], 'four')
    detect(frames[:8])
    start = time.perf_counter()
    preds = [p.tolist() for i in range(0, len(frames), 8) for p in detect(frames[i:i+8])]
    detect_ms = (time.perf_counter()-start)*1000/len(feet)
    print('detection ms', detect_ms, 'peak allocated MB', torch.cuda.max_memory_allocated()/1e6)
    ego = np.einsum('nji,nj->ni', cams[:, :3, :3], world - cams[:, :3, 3])
    # Project the parked-car proxies into each ego frame for the simulation map only.
    corners = np.array([p['corners'] for p in meta['placement']['vehicle_proxies']])
    a, b, c = meta['ground']
    y = corners[..., 0]*a + corners[..., 1]*b + c
    points = np.stack([corners[..., 0], y, corners[..., 1], np.ones_like(y)], axis=-1)
    transforms = np.linalg.inv(cams) @ reference
    cars = np.einsum('nij,abj->nabi', transforms, points)[..., [0, 2]]
    records = [dict(frame=i, kmh=float(speeds[i]), foot_camera=ego[i].tolist(),
                    parked=cars[i].tolist(), detections=boxes)
               for i, boxes in enumerate(preds)]
    (OUT/'drive.json').write_text(json.dumps(dict(fps=FPS, render_ms=render_ms, detect_ms=detect_ms, frames=records)))
    print('saved', len(records), 'frames to', OUT)


if __name__ == '__main__':
    main()
