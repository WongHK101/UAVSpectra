# Exporting L-mix records

Use the renderer's actual post-projection visibility. Keep its native sort order, alpha cap, contribution threshold and early termination. Use the same Gaussian order and camera as the moment export. There is no new camera fit.

## CPU reference

From `evaluation/`:

```python
from tools.measured_geometry_v1.lmix import gaussian_terms, dense
from tools.measured_geometry_v1.lmix_packet import save_sidecar

terms = gaussian_terms(mu, q, s, z, w2c, k)
arrays = dense(terms, offsets, ids, weights, height, width, stride=1)
record.setdefault("lmix", {})["proxy"] = save_sidecar(
    root, "lmix/umgs/000.npz", record["sha256"], record["camera_identity_sha256"],
    "umgs", **arrays)
```

- `root` is the directory containing the manifest. The example updates one method's packet record in memory. Assign a distinct relative path per method, track and view, then serialize the updated manifest and use its new checksum.
- `mu[N,3]`, `q[N,4]` (wxyz) and `s[N,3]` are model centers, rotations and positive axis scales, not log-scales. `z[N]` is the renderer's axial center depth. Supply visible Gaussians only, remapping indices consistently. `w2c` maps model coordinates to the OpenCV camera. `k=(fx,fy,cx,cy)` uses zero-based pixel centers. For MVS all lengths must be in the original SfM units, including scales and translations.
- `offsets` (signed integer) is a CSR pointer array, one row per sampled pixel plus the final pointer. `ids` indexes the Gaussian arrays; `weights` contains positive original transmittance times alpha. Empty rows have equal adjacent offsets. The output arrays are `lmix_camera_z`, `alpha`, `m1` and `fallback_mass`.
- For LiDAR use `stride=4`, with CSR rows starting at (0,0) in row-major order on the sampled grid. Use `record["camera_record_sha256"]` and key `"lidar"` in the native export.
- For checkpoints, save the sparse layer arrays **instead** of dense depth. Use key `"gcp"` and the same native camera hash. Pass `mu, q, s, z, pixel, ids, weight` as keyword arrays. Each contribution has one flat native `pixel=y*width+x`, Gaussian index and positive `weight`. Collect the union of all checkpoint neighborhoods in the view, once per pixel. The scorer derives subpixel coordinates from the original rays. It checks opacity and first moment against the native packet before taking the mixture median.

## Checkpoint replay

[Table XVII](../../README.md#checkpoint-sensitivity) starts after bilinear pooling. In [rays.npz](../../../results/sensitivity/rays.npz), `offsets` groups the center depths `z`, pooled weights and pixel offsets `delta` by ray. For a camera-space covariance factor $F$ with $S=FF^T$, `jf` stores $JF$ and `dz` stores $e_z^T F$. The replay recomputes both the conditional mean and variance at each low-pass setting.

For quantile $q$, the bisection bounds are the smallest and largest component quantiles $m_i+s_i\Phi^{-1}(q)$. A depth $d$ gives `origin + d * direction` relative to the surveyed checkpoint in model coordinates. After the two geometric medians, `to_enu` maps the residual to east, north and height in metres.

## CUDA kernels

The optional [kernels](cuda/) operate on 16×16 tile lists from Graphdeco or classic unpacked gsplat. Build in this directory with a toolkit and architecture matching the renderer, for example:

```bash
nvcc -std=c++17 -O3 -arch=sm_120 --shared -Xcompiler -fPIC cuda/blend.cu -o cuda/blend.so
nvcc -std=c++17 -O3 -arch=sm_120 --shared -Xcompiler -fPIC cuda/weights.cu -o cuda/weights.so
```

Pass contiguous tensors on the current device's default stream. `buf=(xy, conic, z, ids, bounds)`: float32 screen centers [N,2], conic coefficients and opacity [N,4], axial depth [N], sorted int32 intersection IDs [L] and int32 tile intervals [tiles,2] with exclusive ends. Graphdeco uses the geometry, binning and image buffers. For gsplat, use `means2d`, concatenate `conics` and `opacities`, and take `flatten_ids` and consecutive `isect_offsets` (last end L). Set `gsplat=True` only for this rasterizer; its half-pixel offset applies to visibility, not the calibrated zero-based camera. Keep the full model arrays in the buffer's original order.

```python
from tools.measured_geometry_v1.lmix_cuda import checkpoint_layers, dense_cuda

model = (mu, q, s)
layers = checkpoint_layers(buf, model, height, width, checkpoint_pixels, gsplat=False)
surface = dense_cuda(buf, model, w2c, k, height, width, stride=4, gsplat=False)
for track, arrays in [("gcp", layers), ("lidar", surface)]:
    record.setdefault("lmix", {})[track] = save_sidecar(
        root, f"lmix/{track}/000.npz", record["sha256"],
        record["camera_record_sha256"], "umgs", **arrays)
```

Call each track for its required views. Use the proxy camera and stride 1 for MVS. The public API consumes visibility buffers, not a saved RGB render or a depth PNG.

The survey runs use normalization scale 1. For a different scale, divide dense `m1` and `lmix_camera_z` by the recorded dataparser scale (model units per source unit) before saving, exactly as for the source-unit moments. Keep checkpoint layers in renderer units; the scorer divides their depth by the dataparser scale once.
