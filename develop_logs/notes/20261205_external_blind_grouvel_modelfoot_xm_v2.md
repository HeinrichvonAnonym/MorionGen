# Erratum · Grouvel model-foot forceplate and lumbar transfer

The v1 adapter treated plate-local Type-2 channels as sign-reversed lab components. Correcting the rotation reduced walking forceplate moment closure from **126.06 to 61.43 N·m** and left/right CoP RMS from **169.73/161.86 to 74.76/73.36 mm**. The primary walking mean per-trial p95 L5/S1 compression error changed from **10.58% to 1.001517%**. The preregistered <1% test failed.

This is a post-outcome erratum. The earlier outcomes and forensic estimates were known before the correction. It supersedes the measured-wrench X and M2 results in the original model-foot report. The external forceplate wrench is the reference. L5/S1 compression and shear in both arms are model-derived. [Original report](20261205_external_blind_grouvel_modelfoot_xm.md)

## Plate rotation and moment transport

For ordered lab-frame corners c0–c3, the adapter normalizes (c0−c1)+(c3−c2) and (c0−c3)+(c1−c2) to obtain plate axes px and py. The third axis is px × py. These columns give the plate-to-lab rotation. All three registered plates gave diag(−1,+1,−1). Each force and center moment is rotated by WORLD × R. Center moments are converted from N·mm to N·m, then center × rotated force is added in world coordinates. All registered ORIGIN vectors are zero. [C3D corner convention](https://www.c3d.org/HTML/Documents/forceplatformcorners.htm) · [Type-2 origin convention](https://www.c3d.org/HTML/Documents/type24.htm)

All 141 references were re-exported from hash-verified C3Ds. All 460,320 native samples preserved the prior AP and vertical forces and reversed the ML force. The independent transport check removed the old world-origin lever-arm moment, transformed the center moment and reapplied the lever arm with corrected force. Its maximum absolute discrepancy was 1.42e-14 N·m. All 18 adapter tests passed, including the registered plate corners, a translated and rotated plate, and the sign of the world-origin moment.

## X · Ground reaction, center of pressure and closure

Walking contributed 122/126 recordings and 10,196/109,069 paired 250 Hz ticks (9.35%). Running contributed 14/15 recordings and 879/5,763 ticks (15.25%). All 141 native disposition arrays, plate assignments and paired masks matched v1 sample for sample. Coverage is conditional on the model-foot clearance and full-plate containment checks.

| Metric | Walking v1 | Walking corrected | Running v1 | Running corrected |
| --- | --- | --- | --- | --- |
| Left GRF RMSE (N) | 79.17 | 70.54 | 160.07 | 155.13 |
| Left GRF RMSE (BW) | 0.1258 | 0.1135 | 0.2274 | 0.2192 |
| Left CoP RMS (mm) | 169.73 | 74.76 | 190.13 | 77.98 |
| Left r, vertical | 0.983 | 0.983 | 0.986 | 0.986 |
| Left r, AP | 0.834 | 0.834 | 0.660 | 0.660 |
| Left r, ML | -0.691 | 0.691 | -0.386 | 0.386 |
| Right GRF RMSE (N) | 64.19 | 53.68 | 94.56 | 86.10 |
| Right GRF RMSE (BW) | 0.0963 | 0.0805 | 0.1546 | 0.1393 |
| Right CoP RMS (mm) | 161.86 | 73.36 | 197.42 | 84.75 |
| Right r, vertical | 0.993 | 0.993 | 0.992 | 0.992 |
| Right r, AP | 0.870 | 0.870 | 0.871 | 0.871 |
| Right r, ML | -0.741 | 0.741 | -0.593 | 0.593 |
| Worse-foot GRF RMSE (BW), equal-trial mean | 0.1312 | 0.1034 | 0.2431 | 0.2238 |

Per-foot values pool paired samples. AP and ML are signed laboratory axes. Across both strata and all 136 paired recordings, the corrected pooled left/right ML correlations were 0.636/0.722. This sample pooling did not reproduce the supplied offline values of +0.707/+0.762. The source of that difference is unverified. CoP RMS uses defined predictions with measured vertical force above 0.05 BW. The following signed biases use prediction minus measurement, pooled across loaded feet and frames.

| Cohort | v1 CoP bias AP / ML (mm) | Corrected CoP bias AP / ML (mm) | Defined foot-samples |
| --- | --- | --- | --- |
| Walking | -2.74 / -1.51 | -3.12 / -1.51 | 10,710 |
| Running | +52.87 / -11.32 | +3.46 / -11.32 | 874 |
| All | +1.46 / -2.25 | -2.62 / -2.25 | 11,584 |

Taking measurement minus prediction gives a corrected walking CoP bias of +3.12 mm AP and +1.51 mm ML, consistent with the supplied bias.

The original historical worse-foot references were Han 0.2192 BW and OpenCap 0.2626 BW. Closure below uses the same bilateral kinematic demand and world origin for J and forceplates. BWH is body weight times height. The JSON gives all six component RMS values, cohort aggregates and individual trial results.

| Metric | Walking v1 | Walking corrected | Running v1 | Running corrected |
| --- | --- | --- | --- | --- |
| Plate force (N) | 84.27 | 71.47 | 188.42 | 180.48 |
| Plate moment (N·m) | 126.06 | 61.43 | 262.98 | 142.34 |
| Plate force (BW) | 0.1318 | 0.1132 | 0.2776 | 0.2632 |
| Plate moment (BWH) | 0.1177 | 0.0602 | 0.2436 | 0.1296 |
| J force (N) | 10.06 | 10.06 | 15.59 | 15.59 |
| J moment (N·m) | 41.52 | 41.52 | 41.35 | 41.35 |
| J force (BW) | 0.0156 | 0.0156 | 0.0208 | 0.0208 |
| J moment (BWH) | 0.0372 | 0.0372 | 0.0359 | 0.0359 |

## M2 · FBLS L5/S1 compression and shear

Both 238-muscle PhysON arms used the same fixed model, trial IK and 10 Hz scored samples. The corrected replay reproduced the original IK hashes for all 135 paired trials. The J-driven scored compression and shear series matched v1 exactly. Each compression error is the absolute difference divided by the plate-driven estimate with a 0.1 BW floor, expressed as a percentage. Values below weight trials equally. The validity subset requires both arms to pass the frozen gates.

| Metric | Walking v1 | Walking corrected | Running v1 | Running corrected |
| --- | --- | --- | --- | --- |
| All pairs · trials | 122 | 122 | 13 | 13 |
| All pairs · 10 Hz samples | 404 | 404 | 36 | 36 |
| All pairs · p95 compression APE (%) | 10.581910 | 1.001517 | 8.295131 | 0.920642 |
| All pairs · peak compression APE (%) | 10.90 | 1.05 | 8.12 | 0.96 |
| All pairs · shear RMSE (N) | 45.80 | 3.88 | 133.45 | 20.72 |
| All pairs · absolute p95 shear difference (N) | 48.73 | 4.74 | 150.25 | 17.72 |
| All pairs · absolute peak shear difference (N) | 50.13 | 5.05 | 156.73 | 21.15 |
| Both valid · trials | 121 | 122 | 11 | 11 |
| Both valid · 10 Hz samples | 402 | 404 | 32 | 32 |
| Both valid · p95 compression APE (%) | 10.425508 | 1.001517 | 8.613257 | 0.825162 |
| Both valid · peak compression APE (%) | 10.73 | 1.05 | 8.40 | 0.86 |
| Both valid · shear RMSE (N) | 45.20 | 3.88 | 129.79 | 14.47 |
| Both valid · absolute p95 shear difference (N) | 48.39 | 4.74 | 158.28 | 16.85 |
| Both valid · absolute peak shear difference (N) | 49.80 | 5.05 | 164.06 | 18.66 |

Four walking and two running recordings had no common 10 Hz sample. The median paired trial contributed three such samples in each cohort. The Han historical p95 compression reference was 0.82%.

## Reused J and M1 results and audit

All 141 J prediction archives and all 141 M1 result, series and raw output files were verified by SHA-256 and reused. M1 recorded 13 failures in 20,230 attempted frames (0.064%). Synchronized, muscle-identified sEMG was unavailable. The underlying model-foot hulls came from the previously frozen actor models. Exact identity with the sealed eight-baseline shoe assets remains unverified.

Adapter commit `684a041256286658f581c505f88b4cd649a5bfac` ran against frozen core `fc03879432c8b1bc8dfb8e7cc184d82823e62e15`. The original preregistration SHA-256 is `540d355c141a3a91a8c88d7283e1ce8cd8bcbe7d40ed86def2206d4c081a1eb0`. The post-outcome replay input lock is `cd9932ca9139b5edef5640b48c9b26a2a0ef05bef4b996579354f224d0b282cc`. Ten single-threaded workers shared a 17 GiB cgroup cap per batch. The new output tree retains 141 raw re-exports, 141 X comparisons and 141 M2 dispositions. The original audit index and all 595 original job receipts, mount maps and trace digests also verified.

The corrected run recorded **zero forbidden or unresolved opens** across 426 isolated jobs and 426 traces. Coverage includes adapter tests, numerical workers, aggregation and forensic checks. Host orchestration and report rendering are outside syscall coverage. Receipt SHA-256 `cd927429a4a78567b7d35d784a7b22bb28acfd0abd49994b98113036659e891f`. [Access receipt](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261204_external_blind_grouvel_laas/stage1b_modelfoot_c3dtype2_fix/access_receipt.json) · [Full traces and numerical outputs](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261204_external_blind_grouvel_laas/stage1b_modelfoot_c3dtype2_fix/audit) · [Side-by-side JSON ledger](20261205_external_blind_grouvel_modelfoot_xm_v2.summary.json)
