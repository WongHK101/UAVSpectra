<h1 align="center">UAVSpectra</h1>
<p align="center"><strong>Benchmarking Spectral and Geometric Fidelity in UAV Multispectral 3D Reconstruction</strong></p>

<p align="center">
  <a href="#dataset"><strong>Download dataset</strong></a> &nbsp;·&nbsp;
  <a href="#benchmark-film">Film</a> &nbsp;·&nbsp;
  <a href="#four-track-evaluation">Protocol</a> &nbsp;·&nbsp;
  <a href="#umgs">UMGS</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="evaluation/README.md">Evaluation</a>
</p>

![Eucalyptus: registered red and near-infrared bands, RGB, NDVI and MVS relief. Urban100K: airborne LiDAR, controls and checkpoints. The inset shows control point G14.](assets/overview.webp)

<p align="center"><strong>21 UAV scenes with MVS meshes</strong> &nbsp;·&nbsp; <strong>6 urban sites with LiDAR and RTK-surveyed ground points</strong></p>

At a canopy edge, a small shift between bands can pair the near-infrared signal of leaves with the red signal of bare soil. **UAVSpectra** tests how accurately a reconstruction reproduces the observed spectra and locates the corresponding surfaces in 3D.

<details>
<summary><strong>Abstract</strong></summary>

Vegetation indices are widely used to monitor crops and forests. Extending these maps to three dimensions requires assigning each measurement to the correct surface. Registration is challenging because narrowband images capture less textural detail than RGB images and overhead views reveal little of vertical surfaces. Even when all bands can be reconstructed, geometric misalignment can mix responses from different objects in a single index value. Novel-view rendering scores alone cannot establish whether these values are correctly located.

We introduce UAVSpectra, the first drone dataset for multispectral three-dimensional reconstruction spanning croplands, orchards, forests, and cities. It comprises 21 scenes with RGB and narrowband imagery, complemented by airborne laser scans and ground points surveyed by real-time kinematic satellite positioning. UAVSpectra is the first such benchmark to jointly evaluate spectral fidelity, depth consistency, surface accuracy, and three-dimensional positioning. Our four-track protocol uses L-mix, the median of a pixel-conditioned Gaussian mixture, to estimate depth for all three geometric tests.

To preserve correspondence across bands, our baseline UMGS registers each band to RGB images with one weighted homography per flight and learns its appearance with geometry and opacity fixed. Among the four main configurations, UMGS leads on all eight image metrics and has the lowest relative depth error in each of six scenes. At the two surveyed test sites it also yields the lowest surface and positioning errors, with three-dimensional checkpoint root mean square errors of 4.36 and 6.71 centimeters.

</details>

## Benchmark film

https://github.com/user-attachments/assets/3b49b2cb-7bf0-4d39-beff-374ced82650d

[Download the full-quality film](https://github.com/WongHK101/UAVSpectra/releases/download/lmix-v1/UAVSpectra_Benchmark_Film_Lmix_MVS21.mp4) · 90 s · 1080p · 171.48 MB

**00:05** All 21 scenes · **00:10** MVS · **00:15** LiDAR and RTK · **00:20** L-mix · **00:25** UMGS
<br>**00:30** Four vegetation scenes · **00:50** Urban3K · **01:05** Urban5K · **01:20** NDVI and positioning

## Dataset

**[Download from Baidu Netdisk](https://pan.baidu.com/s/11o_eXMEXjP4yH16395O5nQ)**

Request the access code by email (提取码可联系): <1047927843@qq.com> / <hhq@st.gxu.edu.cn>

Each capture group contains an RGB image and four narrowband images: green, red, red edge and near-infrared. The collection spans seven vegetation types and six urban sites. The urban LiDAR surveys cover 0.37 to 12.68 hectares per site.

| Scenes | Count | RGB + four bands | MVS mesh | Airborne LiDAR + RTK GNSS |
|:---|---:|:---:|:---:|:---:|
| Crops, orchards and forest stands | 15 | Yes | Yes | No |
| Urban3K, Urban5K, Urban10K, Urban20K, Urban50K and Urban100K | 6 | Yes | Yes | Yes |

**Six scenes for method comparison.** Urban3K and Urban5K let us compare image-derived depth with independent survey measurements. The four vegetation scenes cover dense tree canopy (Eucalyptus), crop rows (Maize-02 and Cassava) and widely spaced crowns (Papaya). **Eucalyptus** in the paper and score tables is **Eucalyptus-01** in the 21-scene collection.

![The 21 UAVSpectra scenes and camera layouts for the six comparison scenes.](assets/scenes.webp)

*Red frames mark the six comparison scenes. In the camera layouts below, dots indicate training views and diamonds indicate test views.*

## Four-track evaluation

The protocol assesses the same reconstruction against four references. Held-out images test band and vegetation index fidelity. MVS depth tests depth consistency, airborne LiDAR measures surface accuracy, and independent RTK checkpoints measure 3D positioning accuracy.

![Urban5K: RGB rendering, a photographed survey target, LiDAR and the MVS mesh, with references and metrics for each track.](assets/tracks.webp)

*The three overviews share a viewpoint. The RGB rendering and the photograph of control point G02 are enhanced for display.*

**One depth estimate for three geometry tracks.** [L-mix](evaluation/README.md) keeps the rasterizer's visibility weights and models how each Gaussian's depth varies across its projected footprint. At each pixel it takes the median of the resulting continuous mixture. The same rule supplies depth for MVS, LiDAR and checkpoint evaluation.

![MVS reference and three depth estimates of one Urban5K UMGS reconstruction.](assets/lmix.webp)

*Urban5K, first test view. Expected depth averages center depths. The discrete median selects a conditional mean. L-mix retains each Gaussian's conditional depth spread.*

## UMGS

The [UMGS baseline](baseline/) uses one weighted mean homography per band and flight to register the narrowband images to RGB. It fits Gaussian geometry and opacity to RGB, keeps both fixed, and learns each band's appearance within its valid footprint. At each viewpoint, all four bands share the same visibility weights, so NDVI, GNDVI and NDRE are computed from spatially corresponding responses.

![UMGS pipeline from RGB geometry and cross-sensor alignment to band fitting and vegetation index maps.](assets/baseline.webp)

## Results

### Four configurations on six scenes

We compare **UMGS**, [Joint-Optimized (JO)](https://doi.org/10.2312/vmv.20251237), **JO + SIG** and [MS-Splatting](https://doi.org/10.1111/cgf.70337) with its neural color decoder. JO + SIG adds the spectral-invariant geometry mechanism to JO: it blocks direct narrowband photometric gradients to geometry and opacity.

**UMGS leads on all eight image metrics in each of the six scenes.** The table averages scenes equally. MS averages four narrow bands; PSNR is in dB, SAM in degrees, and index errors are RMSE.

| Configuration | RGB PSNR ↑ | MS PSNR ↑ | MS SSIM ↑ | MS LPIPS ↓ | SAM ↓ | NDVI ↓ | GNDVI ↓ | NDRE ↓ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **UMGS** | **26.80** | **24.44** | **0.764** | **0.211** | **4.887** | **0.118** | **0.097** | **0.064** |
| MS-Splatting | 20.30 | 18.11 | 0.617 | 0.360 | 14.205 | 0.277 | 0.225 | 0.131 |
| JO + SIG | 22.89 | 19.58 | 0.661 | 0.297 | 14.131 | 0.291 | 0.248 | 0.193 |
| JO | 18.60 | 17.61 | 0.609 | 0.365 | 19.450 | 0.304 | 0.255 | 0.182 |

![NDVI from observed bands and four configurations for all six comparison scenes.](assets/ndvi.webp)

*Each column shows the same crop of the first test view in filename order, on a shared scale from −1 to 1.*

### Spectral fidelity and 3D positioning

UMGS has the lowest MVS absolute relative depth error (AbsRel) in each scene. Its six-scene mean is **0.0268**. In the two surveyed test scenes it also has the lowest 3D RMSE at the four independent checkpoints per site and the smallest Chamfer-L1 distance (CD-L1) to airborne LiDAR.

| Scene | Configuration | NDVI RMSE ↓ | 3D RMSE (m) ↓ | CD-L1 (m) ↓ | MVS AbsRel ↓ |
|:---|:---|---:|---:|---:|---:|
| **Urban3K** | **UMGS** | **0.076** | **0.0436** | **0.1202** | **0.0054** |
| Urban3K | JO + SIG | 0.249 | 0.9568 | 0.7772 | 0.0241 |
| Urban3K | MS-Splatting | 0.214 | 0.0972 | 0.8012 | 0.1035 |
| Urban3K | JO | 0.220 | 0.4925 | 3.5820 | 0.2313 |
| **Urban5K** | **UMGS** | **0.096** | **0.0671** | **0.2727** | **0.0137** |
| Urban5K | JO + SIG | 0.354 | 4.6124 | 4.9407 | 0.2542 |
| Urban5K | MS-Splatting | 0.316 | 6.0480 | 10.5313 | 0.4683 |
| Urban5K | JO | 0.372 | 12.4058 | 11.4396 | 0.5172 |

**Urban5K.** MS-Splatting has lower NDVI error than JO + SIG, but higher checkpoint error. **Urban3K.** JO + SIG ranks second on both scene-wide geometry measures and fourth at checkpoints. Three point errors are below 6.4 cm; the fourth reaches 1.91 m.

**Effect of the depth estimator.** With models and visibility weights fixed, L-mix lowers both checkpoint RMSE and CD-L1 relative to expected depth in all eight surveyed comparisons. It lowers MVS AbsRel in 18 of 24 comparisons and improves gradient agreement in 13.

**Checkpoint sensitivity.** UMGS has the lowest 3D RMSE of the four methods at both sites under all nine L-mix settings. [Table XVII](results/README.md#checkpoint-sensitivity) · [Reproduce on CPU](evaluation/README.md#checkpoint-sensitivity)

[Per-scene scores](results/per-scene.csv) · [Depth estimators and ablations](results/) · [Scoring protocol](evaluation/README.md)

## Quick start

### Prepare the data

Follow the [download instructions](#dataset). Under `UAVSpectra-dataset/`, choose:

- **`all21scenes/`** contains the full collection. Each scene has a mesh at `MVS_proxy/<scene>/scene_mesh.ply`. The `GCP/` subdirectory includes image annotations, surveyed coordinates and control/checkpoint assignments. For Urban50K, follow the supplied 2,208-view manifest; the raw folder contains one additional capture (0001).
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

Use the supplied capture-group split, shared RGB SfM cameras and sparse initialization, and rectified training images. To reproduce the paper when rebuilding SfM from raw images with `--protocol_split`, set `--raw_sfm_protocol all_images`. Only training views contribute to the photometric loss.

See the [UMGS pipeline](baseline/run_spectralindexgs_pipeline.py) and [comparison recipes](evaluation/tools/measured_geometry_v1/training_recipes.py).

### Evaluate a reconstruction

From the repository root in a separate CPU environment, score an Urban3K export with native moment packets and [L-mix layer records](evaluation/README.md). Use a new output directory.

```bash
python -m pip install -r evaluation/requirements.txt
python evaluate.py --metric gcp --scene road --data ../UAVSpectra-dataset \
  --export-root /path/to/method_export --output /path/to/new_scores
```

The command-line scene keys for Urban3K and Urban5K are `road` and `five_k`. The [evaluation guide](evaluation/README.md) covers LiDAR, appearance and proxy depth, including the distinct packet formats and camera checks. The default is L-mix. Select `--readout expected` to reproduce the first-moment control.

## License

See [LICENSE.md](LICENSE.md) and [third-party notices](THIRD_PARTY_NOTICES.md) for the terms covering the code and its dependencies.
