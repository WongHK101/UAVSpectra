"""UAVSpectra L-mix v1: pixel-conditioned axial depth, with fixed visibility."""
import numpy as np
from scipy.special import erf
from scipy.spatial.transform import Rotation


PROTOCOL = "uavspectra_lmix_v1"
MAIN = ("umgs", "sig_mechanism", "ms_splatting_neural", "jo")


def gaussian_terms(mu, q, s, z, w2c, k):
    """Compute the affine depth slope and conditional standard deviation per splat.

    mu: model centers, q: wxyz, s: positive axis lengths, z: renderer camera-z.
    k = (fx, fy, cx, cy) uses zero-based pixel centers. No FOV clamp on J.
    """
    mu, q, s, z, w2c, k = [np.asarray(a, dtype=np.float64) for a in (mu, q, s, z, w2c, k)]
    if (mu.shape != (len(z), 3) or q.shape != (len(z), 4) or s.shape != mu.shape
            or z.ndim != 1 or w2c.shape not in ((3, 4), (4, 4)) or k.shape != (4,)
            or not all(np.isfinite(a).all() for a in (mu, q, s, z, w2c, k))
            or (s <= 0).any() or (z <= 0).any() or min(k[:2]) <= 0):
        raise ValueError("Invalid visible Gaussian or camera parameters")
    cam = mu @ w2c[:3, :3].T + w2c[:3, 3]
    if not np.allclose(cam[:, 2], z, atol=3e-5, rtol=2e-6) or (cam[:, 2] <= 0).any():
        raise ValueError("Renderer z does not match this model and camera")
    rot = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    f = w2c[:3, :3] @ (rot * s[:, None, :])
    uv = cam[:, :2] / cam[:, 2:]
    pix = uv * k[:2] + k[2:]
    dz = f[:, 2, :]
    marginal = np.linalg.norm(dz, axis=1)
    if not (np.isfinite(marginal) & (marginal > 0)).all():
        raise ValueError("Invalid marginal depth distribution")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        jf = (f[:, :2] - uv[:, :, None] * dz[:, None, :]) * (k[:2] / cam[:, 2:])[:, :, None]
        b = jf @ jf.transpose(0, 2, 1) + 0.3 * np.eye(2)
        rhs = (jf @ dz[:, :, None])[:, :, 0]
        det = b[:, 0, 0] * b[:, 1, 1] - b[:, 0, 1] ** 2
        slope = (rhs * b[:, [1, 0], [1, 0]] - rhs[:, ::-1] * b[:, 0, 1:]) / det[:, None]
        slope[det <= 0] = np.nan
        # Stable form of Szz - slope.T @ B @ slope for thin, tilted splats.
        residual = dz - np.einsum("ni,nij->nj", slope, jf)
        sd = np.sqrt((residual ** 2).sum(1) + 0.3 * (slope ** 2).sum(1))
    return pix, slope, z, marginal, sd


def conditional(terms, ids, pixel, dense=False):
    pix, slope, z, marginal, sd = terms
    mean = z[ids] + (slope[ids] * (pixel - pix[ids])).sum(-1)
    sigma = sd[ids]
    if dense:
        mean, sigma = mean.astype("f4"), sigma.astype("f4")
    bad = ~(np.isfinite(mean) & (mean > 0) & np.isfinite(sigma) & (sigma > 0))
    return np.where(bad, z[ids], mean), np.where(bad, marginal[ids], sigma), bad


def mixture_median(mean, sigma, weight):
    """Solve sum w erf((d-m)/(sqrt(2)*s)) = 0; no truncation or opacity floor."""
    mean, sigma, weight = [np.asarray(a, dtype=np.float64) for a in (mean, sigma, weight)]
    if (mean.ndim != 1 or not mean.size or sigma.shape != mean.shape or weight.shape != mean.shape
            or not all((np.isfinite(a) & (a > 0)).all() for a in (mean, sigma, weight))):
        raise ValueError("Expected finite positive mixture components")
    lo, hi = mean.min(), mean.max()
    for _ in range(64):
        mid = (lo + hi) * .5
        if erf((mid - mean) / (np.sqrt(2) * sigma)) @ weight >= 0:
            hi = mid
        else:
            lo = mid
    return float((lo + hi) * .5)


def subpixel(terms, pixel, neighbors):
    """Neighbors in TL, TR, BL, BR order, each (Gaussian indices, T*alpha)."""
    u, v = np.asarray(pixel) % 1
    coeff = [(1-u)*(1-v), u*(1-v), (1-u)*v, u*v]
    ids = np.concatenate([ids for ids, _ in neighbors])
    masses = np.concatenate([c*w for c, (_, w) in zip(coeff, neighbors, strict=True)])
    if (not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any() or (ids >= len(terms[2])).any()
            or not (np.isfinite(masses) & (masses >= 0)).all()):
        raise ValueError("Invalid subpixel contributions")
    unique, inverse = np.unique(ids, return_inverse=True)
    w = np.bincount(inverse, weights=masses)
    unique, w = unique[w > 0], w[w > 0]
    mean, sd, bad = conditional(terms, unique, pixel)
    return mixture_median(mean, sd, w), float(w[bad].sum() / w.sum())


def dense(terms, offsets, ids, weights, height, width, stride=1):
    """Vectorized CPU reference. CSR rows are sampled pixels in row-major order."""
    offsets, ids = np.asarray(offsets), np.asarray(ids)
    weights = np.asarray(weights, dtype=np.float64)
    shape = (len(range(0, height, stride)), len(range(0, width, stride)))
    n = shape[0] * shape[1]
    if (stride not in (1, 4) or offsets.shape != (n+1,) or offsets.dtype.kind != 'i'
            or offsets[0] != 0 or offsets[-1] != len(ids) or (np.diff(offsets) < 0).any()
            or ids.dtype.kind not in 'iu' or ids.ndim != 1 or ids.shape != weights.shape
            or (ids < 0).any() or (ids >= len(terms[2])).any()
            or not (np.isfinite(weights) & (weights > 0) & (weights <= 1)).all()):
        raise ValueError("Invalid CSR visibility buffer")
    out = {key: np.zeros(n, dtype='f4') for key in
           ('lmix_camera_z', 'alpha', 'm1', 'fallback_mass')}
    live = np.flatnonzero(np.diff(offsets))
    for i in range(0, len(live), 4096):
        rows = live[i:i+4096]
        left, right = offsets[rows[0]], offsets[rows[-1]+1]
        start = offsets[rows] - left
        j = np.repeat(np.arange(len(rows)), offsets[rows+1]-offsets[rows])
        xy = np.column_stack((rows % shape[1], rows // shape[1])) * stride
        g, w = ids[left:right], weights[left:right]
        m, sd, bad = conditional(terms, g, xy[j], dense=True)
        m, sd = m.astype('f4').astype('f8'), sd.astype('f4').astype('f8')
        lo, hi = np.minimum.reduceat(m, start), np.maximum.reduceat(m, start)
        for _ in range(56):
            if np.array_equal(lo.astype('f4'), hi.astype('f4')):
                break
            mid = (lo + hi) * .5
            upper = np.add.reduceat(w * erf((mid[j] - m) / (np.sqrt(2)*sd)), start) >= 0
            hi, lo = np.where(upper, mid, hi), np.where(upper, lo, mid)
        out['lmix_camera_z'][rows] = (hi + lo) * .5
        out['alpha'][rows] = np.add.reduceat(w, start)
        out['m1'][rows] = np.add.reduceat(w * terms[2][g], start)
        out['fallback_mass'][rows] = np.add.reduceat(w * bad, start)
    return {key: a.reshape(shape) for key, a in out.items()}
