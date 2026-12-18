<h1 align="center">UAVSpectra</h1>
<p align="center"><strong>A Benchmark for Multispectral 3D Reconstruction in UAV Scenes</strong></p>

<p align="center">
  <a href="#dataset"><strong>Download dataset</strong></a> &nbsp;·&nbsp;
  <a href="#benchmark-film">Film</a> &nbsp;·&nbsp;
  <a href="#umgs">UMGS</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="evaluation/README.md">Evaluation</a>
</p>

![Eucalyptus: registered red and near-infrared bands, RGB, NDVI and MVS relief. Urban100K: airborne LiDAR with ground controls and checkpoints, including G42.](assets/overview.webp)

<p align="center"><strong>21 UAV scenes</strong> &nbsp;·&nbsp; <strong>17 scenes with MVS proxies</strong> &nbsp;·&nbsp; <strong>6 with LiDAR and RTK-surveyed GCPs</strong></p>

At a canopy edge, a small shift between bands can pair the near-infrared signal of leaves with the red signal of bare soil. **UAVSpectra** tests how accurately a reconstruction reproduces the observed spectra and locates the corresponding surfaces in 3D.

<details>
<summary><strong>Abstract</strong></summary>

Vegetation indices are widely used in agriculture and forestry, primarily as 2D maps. Extending them to 3D canopy surfaces is challenging because the contributing bands must sample the same patch of vegetation. Narrowband UAV images typically capture less spatial detail than RGB images, leaving fewer features for structure from motion (SfM) and multi-view stereo (MVS). Views from above provide limited coverage of canopy sides, and SfM can fail to register some narrowband images. Even when each band is reconstructed, geometric misalignment can mix signals from different objects in a single index value. Current evaluations emphasize novel-view rendering quality and lack an independent test of the reconstructed geometry.

We introduce UAVSpectra, the first public benchmark to jointly evaluate spectral fidelity, surface accuracy, and 3D positioning accuracy in reconstructions from real UAV RGB and multispectral imagery. It covers 21 scenes, including six urban sites with airborne LiDAR and ground points surveyed by real-time kinematic (RTK) GNSS. Where all three geometric references were available, checkpoint, LiDAR, and MVS depth errors ranked the models identically. Lower normalized difference vegetation index (NDVI) error, however, did not always imply more accurate positioning.

Our reference baseline, UMGS, fits each band's appearance while keeping RGB-derived Gaussian geometry and opacity fixed. It achieves the highest mean band PSNR and lowest mean NDVI RMSE in the main comparison and the lowest checkpoint and LiDAR surface errors in the survey-based comparisons.

</details>

## Benchmark film

https://github.com/user-attachments/assets/28d53e8d-81dd-4afb-8075-ca6a4a2a3705

[Download the full-quality film](https://github.com/WongHK101/UAVSpectra/releases/download/benchmark-film/UAVSpectra_Benchmark_Film_References.mp4) · 90 s · 1080p · 179.03 MB

**Dataset.** See all 21 scenes at **00:05**. Eucalyptus illustrates the MVS surface proxies available for 17 scenes (**00:10**). Urban100K shows the airborne LiDAR and RTK-surveyed ground control points (GCPs) available for all six urban scenes (**00:17.5**).

**Comparisons.** The UMGS baseline (**00:25**) is followed by four vegetation scenes (**00:30**), Urban3K (**00:50**) and Urban5K (**01:05**). The urban sequences compare four configurations along the same camera paths in RGB, near-infrared and NDVI.

## Dataset

**[Download from Baidu Netdisk](https://pan.baidu.com/s/11o_eXMEXjP4yH16395O5nQ)**

Request the access code by email (提取码可联系): <1047927843@qq.com> / <hhq@st.gxu.edu.cn>

Each capture group contains an RGB image and four narrowband images: green, red, red edge and near-infrared. The collection spans seven vegetation types and six urban sites. The urban LiDAR surveys cover 0.37 to 12.68 hectares per site.

| Scenes | Count | RGB + four bands | OpenMVS mesh | Airborne LiDAR + RTK GNSS |
|:---|---:|:---:|:---:|:---:|
| Crops, orchards and forest stands | 15 | Yes | Yes | No |
| Urban3K and Urban5K | 2 | Yes | Yes | Yes |
| Urban10K, Urban20K, Urban50K and Urban100K | 4 | Yes | No | Yes |

**Six scenes for method comparison.** Urban3K and Urban5K let us compare image-derived depth with independent survey measurements. The four vegetation scenes cover dense tree canopy (Eucalyptus), crop rows (Maize-02 and Cassava) and widely spaced crowns (Papaya). **Eucalyptus** in the paper and score tables is **Eucalyptus-01** in the 21-scene collection.

![Held-out RGB views and camera layouts for Urban3K, Urban5K, Eucalyptus, Maize-02, Cassava and Papaya.](assets/scenes.webp)

*Each inset shows the training cameras in teal and the held-out cameras in coral.*

## UMGS

The [reference baseline](baseline/) first fits Gaussian geometry and opacity to RGB images. It keeps both fixed, resets the appearance coefficients and fits each narrow band on its valid image region. Rendering all bands from the same camera then gives spatially corresponding inputs for NDVI, GNDVI and NDRE.

![UMGS pipeline from RGB geometry and cross-sensor alignment to band fitting and vegetation index maps.](assets/baseline.webp)

## Results

### Spectral fidelity across six scenes

**UMGS achieves the lowest error for all three vegetation indices.** We compare UMGS with [Joint-Optimized (JO)](https://doi.org/10.2312/vmv.20251237) and [MS-Splatting with neural color](https://doi.org/10.1111/cgf.70337). Each scene contributes equally. PSNR (dB), SSIM and LPIPS average the four narrow bands. SAM is the spectral angle in degrees. The index columns report RMSE.

| Configuration | PSNR ↑ | SSIM ↑ | LPIPS ↓ | SAM ↓ | NDVI ↓ | GNDVI ↓ | NDRE ↓ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **UMGS** | **24.44** | **0.764** | **0.211** | **4.887** | **0.118** | **0.097** | **0.064** |
| JO 120K | 17.61 | 0.609 | 0.365 | 19.450 | 0.304 | 0.255 | 0.182 |
| MS-Splatting (neural) | 18.11 | 0.617 | 0.360 | 14.205 | 0.277 | 0.225 | 0.131 |

![Reference NDVI above UMGS predictions at matched held-out viewpoints in five scenes.](assets/ndvi.webp)

*Reference NDVI (top) and UMGS (bottom) at the same held-out viewpoints, with a shared scale from −1 to 1.*

### Geometry on the two surveyed comparison sites

**All three geometry measures give the same ranking in each scene.** We compare 3D RMSE at four held-out checkpoints, Chamfer-L1 distance (CD-L1) to airborne LiDAR and absolute relative depth error (AbsRel) against OpenMVS. All configurations share one alignment per scene, fitted to the controls. **JO + SIG** adds [Spectral-Invariant Geometry (SIG)](https://doi.org/10.2312/vmv.20251237) to Joint-Optimized. Narrowband observations no longer update position or opacity directly.

| Scene | Configuration | NDVI RMSE ↓ | 3D RMSE (m) ↓ | CD-L1 (m) ↓ | MVS AbsRel ↓ |
|:---|:---|---:|---:|---:|---:|
| **Urban3K** | **UMGS** | **0.076** | **0.096** | **0.272** | **0.010** |
| Urban3K | JO + SIG | 0.249 | 1.311 | 0.922 | 0.040 |
| Urban3K | MS-Splatting (neural) | 0.214 | 1.404 | 1.826 | 0.135 |
| Urban3K | JO 120K | 0.220 | 2.260 | 4.619 | 0.221 |
| **Urban5K** | **UMGS** | **0.096** | **1.046** | **0.749** | **0.032** |
| Urban5K | JO + SIG | 0.354 | 6.415 | 4.969 | 0.253 |
| Urban5K | MS-Splatting (neural) | 0.316 | 9.456 | 11.147 | 0.474 |
| Urban5K | JO 120K | 0.372 | 18.914 | 13.702 | 0.552 |

**Spectral and spatial accuracy can rank models differently.** In Urban5K, neural-color MS-Splatting gives a lower NDVI error than JO + SIG (0.316 vs. 0.354), while JO + SIG places the checkpoints more accurately (6.415 vs. 9.456 m).

[Per-scene scores (CSV)](results/per-scene.csv) include the six comparison scenes. MVS depth error is measured inside the survey region for the two urban scenes and over the full frame for the vegetation scenes. Blank survey fields indicate that no survey reference is available.

## Quick start

### Prepare the data

Follow the [download instructions](#dataset). Under `UAVSpectra-dataset/`, choose:

- **`all21scenes/`** contains the full collection. The `GCP/` subdirectory includes image annotations, surveyed coordinates and control/checkpoint assignments. For Urban50K, follow the supplied 2,208-view manifest; the raw folder contains one additional capture (0001).
- **`6scenesinpaper/`** contains the comparison archives: captures, rectified inputs, camera records, fixed splits, proxy depths and the two urban survey references.

From the repository root, put the ZIP files from `6scenesinpaper/` in `../UAVSpectra-dataset/` and run:

```bash
python unpack_data.py --data ../UAVSpectra-dataset
```

### Set up UMGS

```bash
conda env create -f environment.yml
conda activate umgs
cd baseline
python -m pip install --no-build-isolation submodules/simple-knn
python -m pip install --no-build-isolation submodules/diff-gaussian-rasterization
python -m pip install --no-build-isolation submodules/fused-ssim
python run_spectralindexgs_pipeline.py --help
cd ..
```

Use the supplied capture-group split, shared RGB SfM cameras and rectified training images. See the [UMGS pipeline](baseline/run_spectralindexgs_pipeline.py) and [comparison recipes](evaluation/tools/measured_geometry_v1/training_recipes.py).

### Evaluate a reconstruction

From the repository root in a separate CPU environment, score an Urban3K export containing `export_manifest.json` and its depth packets. Use a new output directory.

```bash
python -m pip install -r evaluation/requirements.txt
python evaluate.py --metric gcp --scene road --data ../UAVSpectra-dataset \
  --export-root /path/to/method_export --output /path/to/new_scores
```

The command-line scene keys for Urban3K and Urban5K are `road` and `five_k`. The [evaluation guide](evaluation/README.md) covers LiDAR, appearance and proxy depth, including the distinct packet formats and camera checks. The portable proxy scorer compares supplied packets; renderer qualification is separate.

## License

See [LICENSE.md](LICENSE.md) and [third-party notices](THIRD_PARTY_NOTICES.md) for the terms covering the code and its dependencies.
