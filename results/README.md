# UAVSpectra results

The default readout is **L-mix**. The four main configurations are UMGS, JO, JO + SIG and MS-Splatting (neural). The six-scene comparison covers 96 held-out views. Each view contributes equally within its scene and each scene contributes equally to the macro mean.

| File | Scope |
|:--|:--|
| [per-scene.csv](per-scene.csv) | Four configurations × six scenes. Image scores, MVS, checkpoints and LiDAR. |
| [bands.csv](bands.csv) | RGB and four individual bands, including both ablations. |
| [ablations.csv](ablations.csv) | UMGS, Free and No mask, scored on the six-configuration MVS support. |
| [mvs.csv](mvs.csv) | Five depth readouts. Select one value of `configurations_in_mask` before comparing results. |
| [survey.csv](survey.csv) | Urban3K and Urban5K: checkpoint RMSE, LiDAR distances and F-scores (fractions). |
| [checkpoints.csv](checkpoints.csv) | Residuals in metres, four independent checkpoints per site. |
| [Checkpoint sensitivity](sensitivity/summary.csv) | Nine L-mix settings, with [point residuals](sensitivity/points.csv) and [observation depths](sensitivity/observations.csv). |
| [registration.csv](registration.csv) | Sampling sensitivity, separate from reconstruction training. |

**Depth.** C-mean is expected center depth (M1/A). C-med and L-med take discrete weighted medians of center depths and pixel-conditioned means, respectively. C-mix and L-mix take medians of continuous mixtures using marginal and conditional distributions. All retain the original visibility weights.

**Support.** The main MVS mask intersects all four methods. The ablation mask also includes Free and No mask, changing support in 14 of 96 views. Compare the ablations against the UMGS rows in the same file. MVS RMSE uses each scene's own reconstruction units. Blank survey cells denote scenes without field measurements.

**Ablations.** Free keeps the training mask and refits geometry and opacity per band, with densification, pruning and opacity resets. Its geometric scores use the NIR branch. No mask keeps RGB support fixed and fits the full frame. The readout comparison does not retrain any model.

**Registration.** Each budget samples training capture groups before filtering, with four band matches per group. Both edge F1 and gradient correlation must stay within 0.005 of the full-training estimate or improve. A budget passes if the fixed sample and at least 95 of 100 temporal-block draws pass, each against its own common-mask reference. The smallest passing budgets were 32 in both urban scenes and 24 in Maize-02. The remaining scenes used the full estimate; no tested budget through 48 passed there. This sampling study does not replace the full-flight estimates used in reconstruction.

## Checkpoint sensitivity

**Table XVII. UMGS checkpoint 3D RMSE (cm).** The left sweep fixes the mixture quantile at 0.50. The right sweep fixes the low-pass variance at 0.30 px². The middle row is the shared default.

| λ (px²) | Urban3K | Urban5K | q | Urban3K | Urban5K |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 4.80 | 6.73 | 0.40 | 3.26 | 14.58 |
| 0.10 | 4.63 | 6.57 | 0.45 | 3.73 | 9.18 |
| 0.30 | 4.36 | 6.71 | 0.50 | 4.36 | 6.71 |
| 0.50 | 4.27 | 6.79 | 0.55 | 4.99 | 7.30 |
| 1.00 | 4.16 | 6.87 | 0.60 | 5.66 | 30.56 |

The [CPU replay](../evaluation/README.md#checkpoint-sensitivity) uses 72 checkpoint observations in Urban3K and 46 in Urban5K per configuration. The CSVs report residuals and RMSE in metres and camera depth in model units. Only the four main configurations receive a rank.
