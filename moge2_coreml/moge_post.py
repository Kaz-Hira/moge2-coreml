"""Known-FoV post-processing for MoGe. Depends only on NumPy; depth masking is optional."""
import numpy as np


def fov_x_from_intrinsics(intrinsics, width):
    """Compute horizontal FoV (degrees) from pixel-unit intrinsics."""
    return np.rad2deg(2 * np.arctan(width / (2 * np.asarray(intrinsics)[..., 0, 0])))


def recover_shift(points, mask, focal):
    """1-variable Levenberg-Marquardt minimizing perspective projection error on a 64x64 nearest sample."""
    points = np.asarray(points, dtype=np.float32)
    h, w = points.shape[-3:-1]
    ys = np.floor(np.arange(64) * h / 64).astype(int)
    xs = np.floor(np.arange(64) * w / 64).astype(int)
    a = w / h
    sx, sy = a / np.sqrt(1 + a*a), 1 / np.sqrt(1 + a*a)
    u = np.linspace(-sx*(w-1)/w, sx*(w-1)/w, w, dtype=np.float32)
    v = np.linspace(-sy*(h-1)/h, sy*(h-1)/h, h, dtype=np.float32)
    uv = np.stack(np.meshgrid(u[xs], v[ys]), axis=-1).reshape(-1, 2)
    xyz = points[ys[:, None], xs].reshape(-1, 3)
    if mask is not None:
        valid = np.asarray(mask)[ys[:, None], xs].reshape(-1)
        uv, xyz = uv[valid], xyz[valid]
    if len(uv) < 2:
        return np.float32(0)
    uv, xyz = uv.astype(np.float64), xyz.astype(np.float64)
    xy, z = focal * xyz[:, :2], xyz[:, 2]
    shift, damping = 0., 0.
    for _ in range(200):
        den = z + shift
        with np.errstate(divide="ignore", invalid="ignore"):
            residual = xy / den[:, None] - uv
            jac = -xy / den[:, None]**2
        if not np.isfinite(residual).all():
            raise ValueError("Initial point for shift optimization contains non-finite values")
        cost = np.sum(residual**2)
        grad = np.sum(jac * residual)
        curvature = np.sum(jac**2)
        if curvature == 0:
            break
        step = -grad / (curvature + damping)
        candidate = shift + step
        with np.errstate(divide="ignore", invalid="ignore"):
            new_cost = np.sum((xy / (z + candidate)[:, None] - uv)**2)
        if np.isfinite(new_cost) and new_cost < cost:
            shift = candidate
            damping = max(damping / 10, 1e-12)
            # Same early termination as reference scipy least_squares(method='lm', ftol=1e-3).
            if (cost-new_cost <= 1e-3*cost and curvature*step*step <= 1e-3*cost) or abs(step) < 1e-8*(1+abs(shift)):
                break
        else:
            damping = max(damping * 10, 1e-3)
            if damping > 1e20:
                break
    return np.float32(shift)


def depth_from_outputs(points, metric_scale, mask, fov_x, apply_mask=False):
    """Recover metric depth from forward outputs. FoV is in degrees."""
    points = np.asarray(points, dtype=np.float32)
    unbatched = points.ndim == 3
    if unbatched:
        points = points[None]
    batch, h, w, _ = points.shape
    masks = None if mask is None else np.asarray(mask).reshape(batch, h, w) > .5
    fovs = np.broadcast_to(np.asarray(fov_x, dtype=np.float32), (batch,))
    scales = np.broadcast_to(np.asarray(metric_scale, dtype=np.float32).reshape(-1), (batch,))
    a = w/h
    focals = a / np.sqrt(1+a*a) / np.tan(np.deg2rad(fovs/2))
    depths = []
    for i in range(batch):
        valid = None if masks is None else masks[i]
        shift = recover_shift(points[i], valid, focals[i])
        depth = (points[i, ..., 2] + shift) * scales[i]
        if apply_mask and valid is not None:
            depth = np.where(valid & (depth > 0), depth, np.inf)
        depths.append(depth)
    result = np.stack(depths).astype(np.float32)
    return result[0] if unbatched else result
