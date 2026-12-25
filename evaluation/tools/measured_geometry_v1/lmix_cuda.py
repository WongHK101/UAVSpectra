"""Optional adapter for the original CUDA kernels, given post-rasterization buffers.

Only the camera and existing renderer's geometry/visibility are inputs.
The CPU reference and the public scorers do not import torch or this module.
"""
import ctypes as ct
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .lmix import gaussian_terms


def _kernel(name, entry, signature):
    f = getattr(ct.CDLL(str(Path(__file__).with_name('cuda') / (name + '.so'))), entry)
    f.argtypes = [ct.c_void_p if c == 'p' else ct.c_int for c in signature]
    f.restype = ct.c_int
    return f


def _call(kernel, *args):
    status = kernel(*(t.data_ptr() if torch.is_tensor(t) else t for t in args))
    if status:
        raise RuntimeError(f"Kernel {kernel.__name__} returned CUDA status {status}")


def _check(buf, height, width):
    xy, conic, z, ids, bounds = buf
    tiles = ((width + 15)//16) * ((height + 15)//16)
    if (not all(a.is_cuda and a.is_contiguous() and a.device == z.device for a in buf)
            or xy.dtype != torch.float32 or conic.dtype != xy.dtype or z.dtype != xy.dtype
            or ids.dtype != torch.int32 or bounds.dtype != torch.int32
            or z.ndim != 1 or xy.shape != (len(z), 2) or conic.shape != (len(z), 4)
            or ids.ndim != 1 or bounds.ndim != 2 or bounds.shape[1] != 2
            or not 0 < tiles <= len(bounds) or min(height, width) <= 0
            or (ids.numel() and (ids.min() < 0 or ids.max() >= len(z)))):
        raise ValueError("Invalid raster buffers")
    ranges = bounds[:tiles]
    if (ranges[:, 0] < 0).any() or (ranges[:, 1] > len(ids)).any() or (ranges[:, 1] < ranges[:, 0]).any():
        raise ValueError("Invalid tile intervals")
    if torch.cuda.current_stream(z.device) != torch.cuda.default_stream(z.device):
        raise ValueError("Run the adapter on the default CUDA stream")


def _numpy(t):
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


def _select(model, gids):
    mu, q, s = model
    return [_numpy(a[gids] if torch.is_tensor(a) else a[_numpy(gids)]) for a in (mu, q, s)]


@torch.no_grad()
def checkpoint_layers(buf, model, height, width, pixels, *, gsplat):
    """Collect four neighbors of all checkpoint locations in one native view."""
    _check(buf, height, width)
    xy, conic, z, ids, bounds = buf
    points = np.asarray(pixels, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or not len(points)
            or not ((points >= 0) & (points < [width, height])).all()):
        raise ValueError("Invalid checkpoint pixels")
    corners = np.floor(points).astype(int)[:, None] + [[0, 0], [1, 0], [0, 1], [1, 1]]
    x, y = np.unique(np.minimum(corners.reshape(-1, 2), [width-1, height-1]), axis=0).T
    tile = (y//16)*((width+15)//16) + x//16
    start, end = _numpy(bounds[tile.tolist()]).T
    intervals = ids.new_tensor(np.column_stack((x, y, start, end))).contiguous()
    n = max(1, int((end-start).max()))
    weights = z.new_zeros((len(x), n))
    with torch.cuda.device(z.device):
        _call(_kernel("weights", "read_mass", "iipppppi"), len(x), n,
              intervals, ids, xy, conic, weights, int(gsplat))
    r, col = torch.where(weights > 0)
    g = ids[intervals[r, 2] + col].long()
    gids, inv = torch.unique(g, return_inverse=True)
    mu, q, s = _select(model, gids)
    return dict(mu=mu, q=q, s=s, z=_numpy(z[gids]), ids=_numpy(inv),
                pixel=(y*width+x)[_numpy(r)], weight=_numpy(weights[r, col]))


@torch.no_grad()
def dense_cuda(buf, model, w2c, k, height, width, *, stride, gsplat, chunk_rows=96):
    """Evaluate one frame in row chunks. Return L-mix and support diagnostics."""
    _check(buf, height, width)
    if stride not in (1, 4) or not 0 < chunk_rows <= 96:
        raise ValueError("Invalid stride or row count")
    xy, conic, z, ids, bounds = buf
    kernel = _kernel('blend', 'raygrid', 'pppppppiiiippppiipp')
    intr = torch.as_tensor(k, device=z.device, dtype=torch.float64).contiguous()
    h, w = (height+stride-1)//stride, (width+stride-1)//stride
    check = z.new_zeros((h*w, 4))
    out = z.new_zeros((h*w, 10))
    shape = intr.new_zeros((len(z), 20))
    gids = torch.unique(ids.long())
    if len(gids):
        mu, q, s = _select(model, gids)
        pix, slope, _, marginal, sd = gaussian_terms(mu, q, s, _numpy(z[gids]), _numpy(w2c), _numpy(intr))
        # Preserve the auxiliary ray-peak fields of the original comparison kernel.
        view = _numpy(w2c).astype(np.float64)
        inv = np.linalg.inv(view[:3, :3])
        rt = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix().transpose(0, 2, 1)
        s = s.astype(np.float64)
        factor = (s.min(1, keepdims=True) / s)[:, :, None] * rt
        v = mu + inv @ view[:3, 3]
        aux = np.concatenate((factor @ inv, factor @ v[:, :, None]), axis=2)
        shape[gids, :13] = shape.new_tensor(np.column_stack((aux.reshape(-1, 12), s.min(1))))
        shape[gids, 13:19] = shape.new_tensor(np.column_stack((pix, slope, marginal, sd)))
    with torch.cuda.device(z.device):
        for row in range(0, h, chunk_rows):
            n = min(chunk_rows, h-row)*w
            ends = ids.new_zeros(n+1)
            mem = ct.c_size_t()
            args = (bounds, ids, xy, conic, z, shape, intr, width, stride, row, n, ends[1:])
            _call(kernel, *args, None, None, None, int(gsplat), 0, None, ct.byref(mem))
            counts = torch.cumsum(ends[1:], 0, dtype=torch.int64)
            size = int(counts[-1])
            if not size:
                continue
            if size >= 1_000_000_000:
                raise ValueError("Use fewer rows per chunk")
            ends[1:] = counts
            scratch = z.new_empty((9, size))
            params = (*args, scratch, check[row*w:], out[row*w:], int(gsplat), size)
            _call(kernel, *params, None, ct.byref(mem))
            tmp = ids.new_empty(max(1, mem.value), dtype=torch.uint8)
            _call(kernel, *params, tmp, ct.byref(mem))
            torch.cuda.synchronize(z.device)
            del params, scratch, tmp
    a, b = _numpy(out).reshape(h, w, 10), _numpy(check).reshape(h, w, 4)
    return dict(lmix_camera_z=a[:, :, 9], alpha=b[:, :, 0], m1=b[:, :, 1], fallback_mass=b[:, :, 3])
