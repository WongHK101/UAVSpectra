"""Bind each L-mix sidecar to real moments and the same camera, without replacing M1."""
from pathlib import Path

import numpy as np

from .contracts import safe_member, sha256, verify_sha
from .lmix import PROTOCOL, gaussian_terms, subpixel


def save_sidecar(root, relative, packet_sha256, camera_sha256, method, **arrays):
    """Return the manifest entry to put under proxy, lidar or gcp."""
    path = safe_member(Path(root), relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, protocol=PROTOCOL, packet_sha256=packet_sha256,
                            camera_sha256=camera_sha256, method=method, **arrays)
    return {'path': relative, 'sha256': sha256(path)}


def load_sidecar(root, entry, method, track):
    item = entry.get('lmix', {}).get(track)
    if not item:
        raise ValueError(f"Missing L-mix {track} record for {method}; export layers before scoring")
    path = safe_member(root, item['path'])
    verify_sha(path, item['sha256'])
    camera = entry['camera_identity_sha256' if track == 'proxy' else 'camera_record_sha256']
    with np.load(path, allow_pickle=False) as archive:
        for key, value in (('protocol', PROTOCOL), ('packet_sha256', entry['sha256']),
                           ('camera_sha256', camera), ('method', method)):
            if archive[key].item() != value:
                raise ValueError('L-mix identity mismatch: ' + key)
        return {k: archive[k] for k in archive.files}


def dense_depth(root, entry, method, track, packet):
    a = load_sidecar(root, entry, method, track)
    step = 1 if track == 'proxy' else 4
    alpha = packet['accumulated_opacity' if step == 1 else 'accumulated_alpha'][::step, ::step]
    m1 = packet['weighted_camera_z_sum'][::step, ::step]
    valid = packet['numeric_valid' if step == 1 else 'metric_depth_valid_mask'][::step, ::step].astype(bool)
    if step == 4:
        valid &= alpha >= .5
    for key in ('alpha', 'm1', 'lmix_camera_z', 'fallback_mass'):
        if a[key].shape != alpha.shape or not np.isfinite(a[key][valid]).all():
            raise ValueError('Nonfinite value or incorrect L-mix grid: ' + key)
    for key, expected in [('alpha', alpha), ('m1', m1)]:
        np.testing.assert_allclose(a[key][valid], expected[valid], rtol=5e-5, atol=2e-6, equal_nan=False)
    d, f = a['lmix_camera_z'], a['fallback_mass'][valid]
    if (d[valid] <= 0).any() or (f < 0).any() or (f > a['alpha'][valid]+1e-6).any():
        raise ValueError('Missing L-mix depth or invalid fallback mass')
    mass = a['alpha'][valid].sum(dtype='f8')
    return d, float(f.sum(dtype='f8') / mass) if mass > 0 else None


class CheckpointLayers:
    """One native view. Pixel numbers are flat indices; Gaussian IDs index compact arrays."""
    def __init__(self, layers, camera, packet):
        k = camera['native_camera_array']
        self.scale = float(camera['normalization']['scale'])
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError('Invalid native normalization')
        self.terms = gaussian_terms(layers['mu'], layers['q'], layers['s'], layers['z'],
                                    camera['model_w2c_opencv'], [k[v] for v in ('fx', 'fy', 'cx', 'cy')])
        self.alpha = packet['accumulated_alpha']
        self.m1 = packet['weighted_camera_z_sum']
        self.pixel = layers['pixel']
        self.ids = layers['ids']
        self.weight = np.asarray(layers['weight'], dtype=np.float64)
        if (self.alpha.shape != (k['height'], k['width']) or self.m1.shape != self.alpha.shape
                or self.pixel.dtype.kind not in 'iu' or self.ids.dtype.kind not in 'iu'
                or self.pixel.ndim != 1 or self.pixel.shape != self.ids.shape
                or self.pixel.shape != self.weight.shape or (self.pixel < 0).any()
                or (self.pixel >= self.alpha.size).any() or (self.ids < 0).any()
                or (self.ids >= len(self.terms[2])).any()
                or not (np.isfinite(self.weight) & (self.weight > 0)).all()):
            raise ValueError('Invalid layer buffer')

    def sample(self, u, v):
        width = self.alpha.shape[1]
        neighbors = []
        for dy, dx in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            y = min(int(v) + dy, self.alpha.shape[0]-1)
            x = min(int(u) + dx, width-1)
            take = self.pixel == y * width + x
            ids, weight = self.ids[take], self.weight[take]
            if len(np.unique(ids)) != len(ids):
                raise ValueError('Repeated Gaussian in one pixel')
            np.testing.assert_allclose([weight.sum(), (weight @ self.terms[2][ids]) / self.scale],
                                       [self.alpha[y, x], self.m1[y, x]],
                                       rtol=5e-5, atol=2e-6, equal_nan=False)
            neighbors.append((ids, weight))
        depth, fallback = subpixel(self.terms, (u, v), neighbors)
        return depth / self.scale, fallback
