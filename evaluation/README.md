# UAVSpectra evaluation

Run `evaluate.py` from the repository root. The default geometry readout is **L-mix** (`uavspectra_lmix_v1`). Use `--readout expected` for the C-mean control. This switch changes depth extraction, not the scene alignment, image metrics or common support.

## L-mix

At a zero-based pixel center, keep each contributing Gaussian's original visibility mass $w_i=T_i\alpha_i$. With camera-space covariance $S$, unclipped pinhole Jacobian $J$, and projected center $p$, compute

$$
B=JSJ^T+0.3I,\quad b=B^{-1}JSe_z,\quad m(u)=z+b^T(u-p),\quad s^2=S_{zz}-b^TBb.
$$

The axial depth is the median of the continuous mixture: solve $\sum_i w_i\Phi((d-m_i)/s_i)=\frac{1}{2}\sum_i w_i$. An invalid conditional component uses its own marginal distribution. Unsupported rays stay invalid.

- **Checkpoints:** merge the four neighboring pixels' contributions by Gaussian ID with bilinear coefficients, then condition at the exact annotation. Do not interpolate four medians. Use the supplied control-only transform and aggregate observations within and across view groups.
- **LiDAR:** sample the native grid from (0, 0) every four pixels with opacity at least 0.5. Backproject into the survey region, voxelize at 5 cm and compare both directions.
- **MVS:** use the reference grid without rescaling depth. Evaluate the common valid domain inside the reference first-hit ROI for urban scenes and across the full frame for vegetation.

### Checkpoint sensitivity

Reproduce supplementary Table XVII from the repository root with NumPy and SciPy. The [replay](lmix_sensitivity.py) uses bundled ray contributions, so it needs neither a GPU nor the image archives.

```bash
python evaluation/lmix_sensitivity.py
```

Add `--output new_scores` to save [all three CSVs](../results/sensitivity/). The [two sweeps](../results/README.md#checkpoint-sensitivity) share one default (0.30 px², 0.50). Visibility, cameras and the survey transform stay fixed.

### Exporting depth

A moment image alone cannot recover a mixture. Keep the existing moment packets as support and identity records. Add an `lmix` entry to each relevant `packet_views` row of a new native export, or to each method packet record in the proxy prediction file. The [export guide](tools/measured_geometry_v1/LMIX.md) describes the arrays and CUDA interface. The scorer checks the original packet hash, camera, method, grid, opacity and first moment. Missing L-mix data never triggers a switch to C-mean.

```bash
cd evaluation
python -m unittest tools.measured_geometry_v1.test_lmix test_lmix_sensitivity
cd ..
python evaluate.py --metric gcp --scene road --data ../UAVSpectra-dataset \
  --export-root /path/to/native_export --output /path/to/new_checkpoint_scores
```

## GCP and LiDAR

From the repository root, use `evaluate.py`; `--scene` is `road` or `five_k`.
For LiDAR, supply an export-list JSON:

```json
[
  {"method": "umgs", "root": "/absolute/path/to/export", "manifest_sha256": "SHA256_OF_EXPORT_MANIFEST"}
]
```

```bash
python evaluate.py --metric lidar --scene five_k --data ../UAVSpectra-dataset \
  --exports /path/to/exports.json --output /path/to/new_lidar_scores
```

## Appearance

Run the following from `evaluation/` for the existing interfaces:

```bash
export PYTHONPATH="$(pwd)/../baseline:${PYTHONPATH:-}"
python -m tools.measured_geometry_v1.score_native_appearance --help
```

Appearance requires the rectified inputs, method renders, PyTorch/torchvision
and LPIPS weights. Pass `third_party/appearance` as the runtime root.
The prepared inputs are in `processed/<scene>/` after extraction.

## Proxy Geometry

```bash
python evaluate.py --metric proxy --scene road --data ../UAVSpectra-dataset \
  --predictions /path/to/predictions.json --output /path/to/new_proxy_scores
```

The manifest's `formula` describes the original moment packet, not the selected readout. Supply all test targets and all methods in one predeclared comparison set:

```json
{
  "schema": "uavspectra_proxy_predictions_v1",
  "scene": "road",
  "methods": ["method_a", "method_b"],
  "formula": "M1/A",
  "depth_semantics": "camera_z",
  "depth_units": "source_common_SfM_reconstruction_units_not_metres",
  "alignment": "none",
  "depth_resize_used": false,
  "targets": [{
    "image_name": "DJI_20260602165038_0001_D.JPG",
    "packets": {
      "method_a": {"path": "method_a/000.npz", "sha256": "PACKET_SHA256", "camera_identity_sha256": "FROM_SCENE_JSON",
                   "lmix": {"proxy": {"path": "method_a/000_lmix.npz", "sha256": "SIDE_CAR_SHA256"}}},
      "method_b": {"path": "method_b/000.npz", "sha256": "PACKET_SHA256", "camera_identity_sha256": "FROM_SCENE_JSON",
                   "lmix": {"proxy": {"path": "method_b/000_lmix.npz", "sha256": "SIDE_CAR_SHA256"}}}
    }
  }]
}
```

The example shows one row; include every target from `proxy/<scene>/scene.json`.
Paths are relative to the prediction manifest. Use real renderer accumulators:
`accumulated_opacity`, `weighted_camera_z_sum`, `weighted_camera_z2_sum`,
`expected_camera_z`, `camera_z_variance`, `numeric_valid`. Do not fabricate
opacity or moments from a depth-only image. The proxy format is the frozen
six-array interface; measured GCP/LiDAR use the separate metric-packet v2.

The scorer reuses the original M1/A checks, common masks and metric functions.
It checks packet bytes and declared camera identity, but does not authenticate
the generating renderer: output is labeled `numerical_comparison_producer_unverified`.

The main comparison uses `umgs`, `jo`, `ms_splatting_neural`, and `sig_mechanism` on all six scenes. For the ablations add `free` and `no_mask` and recompute **every** method on that intersection. Select `common_primary`, average views within a scene, then average scenes equally. Keep source-unit RMSE per scene.

Flight registration in the reconstruction data used training groups in Urban5K and included test groups in the other five scenes. The separate [registration sampling analysis](../results/registration.csv) estimates all transforms from training groups alone. Among the main configurations UMGS masks unobserved borders during band fitting. All configurations use the same evaluation masks.

The `third_party/reference` numerical routines, historical exporter registry and moment packet definitions are unchanged. The original scene keys are `road` (Urban3K), `five_k` (Urban5K), `eucalyptus`, `maize` (Maize-02), `cassava` and `papaya`.
