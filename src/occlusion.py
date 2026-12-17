"""Conservative vehicle placement proxies and an opaque vehicle depth layer.

These are image/depth-derived proxies, not a complete collision reconstruction.
All geometry is in the fixed target camera, in meters, with axes right/down/forward.
"""

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def vehicle_proxies(cars, depth, rays):
    """Split adjoining 2D car masks by connectivity in the metric XZ plane."""
    valid = cars.astype(bool) & np.isfinite(depth) & (depth > 2) & (depth < 22)
    points = (rays[valid] * depth[valid, None])[:, [0, 2]]
    if not len(points):
        return []
    # Downsample before graph construction; densely sampled bumpers otherwise
    # create a quadratic adjacency graph. Separate cars must not share one hull.
    _, ids = np.unique(np.floor(points / .08).astype(np.int32), axis=0, return_index=True)
    points = points[ids]
    pairs = cKDTree(points).query_pairs(.28, output_type="ndarray")
    adjacency = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                          shape=(len(points), len(points)))
    count, labels = connected_components(adjacency, directed=False)
    result = []
    for label in range(count):
        cloud = points[labels == label]
        if len(cloud) < 40:
            continue
        center, size, angle = cv2.minAreaRect(cloud.astype(np.float32))
        if max(size) < 2 or min(size) < .45:
            continue  # Tiny disconnected depth artifacts are not car estimates.
        size = list(size)
        major = int(np.argmax(size))
        size[major] = max(size[major], 3.2)
        size[1 - major] = max(size[1 - major], 1.55)
        result.append(dict(center=list(center), size=size, angle=float(angle),
                           samples=len(cloud),
                           corners=cv2.boxPoints((center, tuple(size), angle)).tolist()))
    return result


def expanded_corners(proxy, clearance):
    return cv2.boxPoints((tuple(proxy["center"]),
                         tuple(v + 2 * clearance for v in proxy["size"]),
                         proxy["angle"]))


def overlaps(path, bounds, proxies, clearance):
    """Test every frame's oriented-avatar XZ bounds, including arms and stride."""
    blocked = np.zeros(len(path), bool)
    obstacles = [expanded_corners(p, clearance) for p in proxies]
    for frame, (foot, extent) in enumerate(zip(path, bounds)):
        lo, hi = extent[0] + foot[[0, 2]], extent[1] + foot[[0, 2]]
        actor = np.array([[lo[0], lo[1]], [hi[0], lo[1]],
                          [hi[0], hi[1]], [lo[0], hi[1]]], np.float32)
        blocked[frame] = any(cv2.intersectConvexConvex(actor, car)[0] > 1e-6
                             for car in obstacles)
    return blocked


def plan_placement(depth, pixel, intrinsic, ground, offsets, bounds, proxies,
                   clearance=.05, strict=False):
    """Move the entire original gait behind obstacles, never alter gait timing."""
    def trajectory(z):
        x = (pixel - intrinsic[0, 2]) * z / intrinsic[0, 0]
        start = np.array([x, ground[0] * x + ground[1] * z + ground[2], z])
        return start + offsets

    original = trajectory(depth)
    before = overlaps(original, bounds, proxies, clearance)
    if before.any() and strict:
        raise ValueError(f"Requested path intersects vehicle proxies in {before.sum()} frames")
    # Search a rigid initial-depth shift. Recompute the ground anchor each time;
    # root offsets, speed, heading and pose-to-translation synchronization stay intact.
    # Small nearer adjustments can fit between two parked vehicles; do not move
    # a rejected behind-car request all the way in front of the occluding car.
    deltas = sorted(np.round(np.arange(-.5, 8.001, .05), 4), key=lambda x: (abs(x), x < 0))
    for delta in deltas:
        if depth + delta <= .5:
            continue
        path = trajectory(depth + delta)
        after = overlaps(path, bounds, proxies, clearance)
        if not after.any():
            return path, dict(requested_depth=float(depth), effective_depth=float(depth + delta),
                              depth_shift=float(delta), clearance_m=float(clearance),
                              requested_collision_frames=int(before.sum()),
                              remaining_collision_frames=0, vehicle_proxies=proxies,
                              proxy_basis="stereo + vehicle semantics, XZ clusters and conservative boxes",
                              human_proxy="per-frame 0.5%-99.5% Gaussian-center XZ bounds after orientation",
                              geometry_guarantee="proxy clearance only; not full physical collision")
    raise ValueError("No collision-free placement within 8 m; choose another pixel or heading")


def vehicle_depth_layer(cars, stereo, background_depth, background_alpha):
    """Use valid stereo as a near-surface cap inside the vehicle silhouette.

    The previous low-alpha shortcut must not make opaque car pixels transparent.
    A local depth fill stays inside semantic vehicles; never fill the whole image.
    """
    mask = cv2.morphologyEx(cars.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8)).astype(bool)
    depth = background_depth.copy()
    stereo_valid = mask & np.isfinite(stereo) & (stereo > 2) & (stereo < 40)
    supported = stereo_valid.copy()
    z = np.where(stereo_valid, stereo, 0).astype(np.float32)
    # Fill only 1-pixel holes, requiring at least four valid local supports.
    for _ in range(2):
        sums = cv2.boxFilter(z, -1, (3, 3), normalize=False)
        counts = cv2.boxFilter(supported.astype(np.float32), -1, (3, 3), normalize=False)
        fill = mask & ~supported & (counts >= 4)
        z[fill] = sums[fill] / counts[fill]
        supported |= fill
    existing = depth[supported]
    depth[supported] = np.where(np.isfinite(existing) & (existing > 0),
                                 np.minimum(existing, z[supported]), z[supported])
    # A semantic car remains an occluder even when background splats have low alpha.
    known = (background_alpha >= .55) | mask
    return depth, known, dict(vehicle_pixels=int(mask.sum()),
                              stereo_supported_pixels=int(supported.sum()),
                              low_alpha_vehicle_pixels=int((mask & (background_alpha < .55)).sum()))


def front_coverage(human_depth, background_depth, known):
    # A 4-cm conservative transition reduces depth-order flicker without revealing
    # a human behind a car. Coverage is zero until at least 2 cm in front.
    t = np.clip((background_depth - human_depth - .02) / .04, 0, 1)
    return np.where(known, t * t * (3 - 2 * t), 1).astype(np.float32)
