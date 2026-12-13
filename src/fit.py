"""A small fixed-budget splat trainer. No 3D labels, no test cameras in initialization."""

from street import K, H, W, TRAIN, TEST, RAYS, load, view, Path, torch, np, json, time
from gsplat import rasterization
import sys


def gpu(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def cloud(d, enhanced, rng):
    points = []
    for i in TRAIN:
        depth = d["depth"][i]
        keep = (depth > 0) & ~d["moving"][i]
        if enhanced:
            # Sparse far layer fills missing sky / beyond stereo range.
            far = (
                (depth == 0)
                & (np.indices(depth.shape)[0] < 115)
                & ~d["moving"][i]
                & ~d["cars"][i]
            )
            depth = np.where(far, 100.0, depth)
            keep |= far & (rng.random(depth.shape) < 0.09)
        idx = np.flatnonzero(keep)
        sel = rng.choice(idx, min(len(idx), 15500 if enhanced else 5200), replace=False)
        z = depth.ravel()[sel, None]
        cam = d["c2w"][i]
        xyz = (RAYS.reshape(-1, 3)[sel] * z) @ cam[:3, :3].T + cam[:3, 3]
        color = d["rgb"][i].reshape(-1, 3)[sel] / 255
        points.append(np.c_[xyz, color, z])
    p = np.vstack(points)
    # Prefer nearby, high-resolution observations per voxel.
    p = p[p[:, 6].argsort()]
    _, idx = np.unique(
        np.floor(p[:, :3] / (0.065 if enhanced else 0.12)).astype(np.int32),
        axis=0,
        return_index=True,
    )
    idx = rng.choice(idx, min(len(idx), 380000 if enhanced else 140000), replace=False)
    p = gpu(p[idx])
    radius = (p[:, 6:] / K[0, 0] * 1.55).clamp(0.035 if enhanced else 0.06, 0.9)
    return p[:, :3].contiguous(), p[:, 3:6].contiguous(), radius


def render(params, mat, intr):
    xyz, q, scale, opacity, color = params
    return rasterization(
        xyz,
        q,
        scale.exp(),
        opacity.sigmoid(),
        color.sigmoid(),
        mat[None],
        intr[None],
        W,
        H,
        near_plane=0.3,
        far_plane=240.0,
        render_mode="RGB+ED",
        packed=False,
        backgrounds=xyz.new_tensor([[0.55, 0.58, 0.60]]),
    )[:2]


def fit(s, enhanced, steps, ablate=False):
    import lpips
    from skimage.metrics import structural_similarity

    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)
    root = Path("runs", s, "dense" if ablate else ("plus" if enhanced else "base"))
    root.mkdir(exist_ok=True, parents=True)
    d = load(s)
    mats = gpu(np.linalg.inv(d["c2w"]))
    intr = gpu(K)
    t = time.time()
    xyz, color, r = cloud(d, enhanced, rng)
    n = len(xyz)
    print(s, root, n)
    q = xyz.new_zeros((n, 4))
    q[:, 0] = 1
    params = [
        torch.nn.Parameter(x)
        for x in [
            xyz,
            q,
            r.repeat(1, 3).log(),
            xyz.new_full((n,), -0.5),
            torch.logit(color.clamp(0.01, 0.99)),
        ]
    ]
    rates = [0.007, 0.008, 0.025, 0.045, 0.04]
    opt = torch.optim.Adam(
        [{"params": [p], "lr": lr} for p, lr in zip(params, rates)],
        eps=1e-12,
        fused=True,
    )
    images = gpu(d["rgb"]) / 255
    dep = gpu(d["depth"])
    valid = 1 - gpu(d["moving"])
    for step in range(steps):
        if step % len(TRAIN) == 0:
            batch = rng.permutation(TRAIN)
        i = batch[step % len(TRAIN)]
        opt.zero_grad(set_to_none=True)
        pred, a = render(params, mats[i], intr)
        rgb, z = pred[0, :, :, :3], pred[0, :, :, 3]
        loss = ((rgb - images[i]).abs().mean(-1) * valid[i]).mean()
        if enhanced and not ablate:
            # Geometric regularizers are toggled together for the matched-budget control.
            # Relative disparity error: don't let unreliable distant matches dominate.
            mask = (dep[i] > 0) * valid[i]
            loss = (
                loss
                + 0.035
                * ((dep[i] / z.clamp(min=1.0) - 1).abs().clamp(max=1) * mask).mean()
            )
            loss = loss + 0.02 * ((1 - a[0, :, :, 0]) * mask).mean()
        loss.backward()
        opt.step()
        if step == int(0.75 * steps):
            for group in opt.param_groups:
                group["lr"] *= 0.25
        if step % 200 == 0:
            print(step, float(loss.detach()), round(time.time() - t, 2))
    torch.cuda.synchronize()
    stats = dict(
        points=n,
        steps=steps,
        train_s=time.time() - t,
        peak_MB=torch.cuda.max_memory_allocated() / 1e6,
    )
    torch.save([p.detach().cpu() for p in params], root / "model.pt")
    with torch.inference_mode():
        t = time.time()
        out = [render(params, m, intr) for m in mats]
        torch.cuda.synchronize()
        stats["render_fps"] = len(out) / (time.time() - t)
        pred = torch.cat([x[0] for x in out])
        alpha = torch.cat([x[1] for x in out])[..., 0]
        rendered = pred[..., :3].clamp(0, 1)
        np.savez(
            root / "views.npz",
            rgb=view(rendered.cpu().numpy()),
            depth=pred[..., 3].cpu().numpy(),
            alpha=alpha.half().cpu().numpy(),
        )
        metric = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
        scores = []
        for i in TEST:
            x, y = rendered[i], images[i]
            psnr = -10 * (x - y).square().mean().log10()
            sim = structural_similarity(
                x.cpu().numpy(), y.cpu().numpy(), data_range=1, channel_axis=-1
            )
            dist = metric(
                x.permute(2, 0, 1)[None], y.permute(2, 0, 1)[None], normalize=True
            )
            scores.append([float(psnr), float(sim), float(dist)])
        stats.update(dict(zip(["PSNR", "SSIM", "LPIPS"], np.mean(scores, 0).tolist())))
        stats["per_frame"] = dict(zip(map(str, d["ids"][TEST]), scores))
        print({k: v for k, v in stats.items() if k != "per_frame"})
        (root / "scores.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    fit(sys.argv[1], sys.argv[2] != "base", int(sys.argv[3]), sys.argv[2] == "dense")
