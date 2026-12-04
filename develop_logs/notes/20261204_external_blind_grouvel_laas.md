# Grouvel and LAAS external downstream validation

All 402 recordings have a disposition. All 14 actor models passed the structural and neutral-view checks. The registered plate comparison had zero eligible stances across 141 candidate trials. The external <1% L5/S1 compression hypothesis therefore remains untested. Native neck dynamics returned results for 297 Grouvel trials, of which 270 passed all four cervical gates.

Pre-evaluation tag `v0.1.2-pre-eval-s7-maskfix`, commit `fc03879432c8b1bc8dfb8e7cc184d82823e62e15`. Manifest SHA-256 `33cf6f88c7024f9e6bb90b9f90851b9f9fda4024cc8ba4f445dccf933794222b`. The manifest and S7 regression were frozen at 0/374 evaluation recordings decoded. The earlier projector regression matched finite frames byte for byte in Han s001 (268,354) and AnDy 2274 (200,540). Both actors had zero historical masked-NaN frames. The S7 replay preserved 808/808 native right-foot observations and 41/41 at 20 Hz on the sv calibration recording. The 119 KineLoad and 25 adapter/regression tests passed.

Both complete optical corpora had prior A development exposure. This study assessed frozen downstream transfer. The source markers also enter the kinematic reference. No independent bone poses, EMG outcomes or cervical loads were measured. Historical forceplate qualification predates this registration.

## Structural and kinematic transfer

The 28 calibration recordings contained 66,066 fit frames. All targets were finite. The calibration optimizer converged on 28,530 frames and reported nonconvergence on 37,536. Front, side and back views showed no visible waist separation for any actor. Native back-anchor closure, single geometry scaling and positive principal inertias passed. All ten measured Grouvel statures were within the registered 5% margin. LAAS participant stature and mass were unavailable.

| Lab | Eval recordings | Native K records | Native frames | Converged / failed / unobserved | Mean trial position RMS (mm) | Mean trial orientation RMS (deg) | Head and thorax observed / all evaluation frames |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grouvel | 317 | 297 | 260,893 | 260,867 / 26 / 0 | 19.441 | 13.441 | 260,807 / 268,417 |
| LAAS | 57 | 56 | 60,800 | 60,461 / 216 / 123 | 47.584 | 16.894 | 59,383 / 61,183 |

Maximum native FK discrepancy (translation in m, rotation matrix entry) was 1.78e-15, 2.11e-15 for Grouvel and 1.33e-15, 1.89e-15 for LAAS.

The eight S7 stress encodings require a frozen source rest skeleton, its source model and a public segment-frame binding. Neither optical source definition supplies complete subject geometry. All 14 Stage 1A freezes contain the Protocol D target geometry. The registered source rig was unavailable for each of 353 candidate windows, leaving 2,824 paired encoding comparisons unscored. Both B and C are recorded under the same disposition. The centered interval for every candidate is in the JSON. Native K errors above describe the undegraded projected optical reference.

## External force and muscle endpoints

All 126 assigned walking and 15 assigned running trials yielded three six-component wrenches on the native 1,000 Hz clock, covering 460,320 acquisition ticks. Both strata had zero qualified frames. The registered walking cohort had 43,716 candidate optical frames and running had 2,316. Grouvel provides heel, toe and first-metatarsal landmarks on each shoe. The frozen S8 qualification requires eight independently identified shoe landmarks to establish full containment and contact coverage. The four device markers per foot belong to one IMU. The frozen J attachment routine also needs a complete subject-specific optical polygon on a static or idling recording. None of the ten static recordings provides that polygon.

| Endpoint | Clean walking | Assigned running | Interpretation |
|---|---:|---:|---|
| Paired X GRF, CoP and closure | 0/126 trials | 0/15 trials | N/A |
| M2 compression and shear, full cohort and M2-valid subset | 0/126 | 0/15 | N/A |
| Forward/lateral tipping, floating and time compression | 0/126 clean windows | 0/15 clean windows | N/A for every amplitude and classifier metric |

M1 had 226 Grouvel candidate recordings and zero SO attempts with the required J inputs. Its failure rate is undefined. Both external labs lack documented muscle-identified synchronized sEMG. LAAS lacks measured participant mass. Its precision-landing source documents two floor plates and two instrumented bars. The ledger records each C3D’s four plate-entry heights. Complete side-attributed contact coverage was indeterminate, including during parkour. No floor-only, airborne, bar or mixed intervals were certified.

Historical internal J foot-force errors were 0.2192 BW in Han (27 trials) and 0.2626 BW in OpenCap (94). The historical Han mean trial absolute p95 L5/S1 compression difference was 0.82% across 26 clean trials and 0.81% across 20 M2-valid trials. No external paired estimate was available for comparison. [Han force report](20261130_s8_core2a_v3_interior_cone_cv.md) · [OpenCap force report](20261130_s8_core2b_opencap_confirmation.md) · [Han lumbar report](20261203_m2_protocol_d_v2_j_recheck.md)

## Cervical dynamics

Native Grouvel M3 returned 297 quantitative trials with 62,445 scored load frames. The equal-trial mean skull-fit error was 0.156°, SO failure fraction 0.000%, and reserve RMS 0.059 Nm. Total failed SO steps were 0. The following loads are equal-trial means of each trial’s p95 values. They are model-derived.

| Joint | Compression (BW) | Total shear (N) |
|---|---:|---:|
| C7_T1 | 0.467 | 243.343 |
| C0_C1 | 0.341 | 114.342 |

| Grouvel stratum | Native M3 results | Passed all gates | Scored load frames | Mean trial SO failure (%) |
|---|---:|---:|---:|---:|
| CalibrationTask | 30 | 30 | 20514 | 0.000 |
| Synchronization | 25 | 8 | 2531 | 0.000 |
| chair_or_stool | 46 | 36 | 25950 | 0.000 |
| insufficient_named_markers | 0 | 0 | 0 | N/A |
| running_assigned | 15 | 15 | 435 | 0.000 |
| running_no_correct_plate | 4 | 4 | 97 | 0.000 |
| static_no_plate | 10 | 10 | 130 | 0.000 |
| walking_assigned | 126 | 126 | 9717 | 0.000 |
| walking_no_correct_plate | 41 | 41 | 3071 | 0.000 |

Of the 27 trials with a failed cervical gate, 26 exceeded the reserve criterion, one had less than 90% simultaneous rotation coverage and one exceeded the 2° mean skull-fit limit. One trial failed two criteria. Position-only encodings have no head-rotation measurement. Modeled LAAS cervical loads were N/A. The JSON includes equal-trial and equal-actor summaries, per-actor outcomes, each trial’s gate checks, segment masks and both cervical joints.

## Boundary and recording ledger

Across Stages 1B and 1C, 711 isolated attempts produced 711 inherited syscall traces and 0 forbidden or unresolved opens. Two initial cervical workers stopped before dynamics when their historical cache path was read-only. They reused their completed pose caches under per-job storage on the study volume. Production batches used 10–12 single-threaded numerical workers when sufficient independent jobs remained. The combined hard memory limit during the main K/M3 overlap was 17 GiB. The resource monitor sampled a peak of 3.85 GiB after sampling began. The access receipt distinguishes these attempts from scientific failures. [Access receipt](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261204_external_blind_grouvel_laas/phase1/stage1bc_access_receipt.json) · [Stage 1B checkpoint](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261204_external_blind_grouvel_laas/phase1/stage1b_checkpoint.json) · [Full numerical ledger](20261204_external_blind_grouvel_laas.summary.json) · [Route dispositions](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261204_external_blind_grouvel_laas/phase1/all_route_dispositions.jsonl)

All 402 rows follow. The native K column gives converged / attempted frames when available. The M3 column refers to native cervical dynamics. All evaluation rows carry the S7, X, M1 and M2 eligibility decisions documented above.

<details><summary>grouvel/P01</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| P01_S01_2minWalk_01 | walking_no_correct_plate | 310 | 310/310 | outside_M2 | pass |
| P01_S01_2minWalk_02 | walking_assigned | 316 | 316/316 | no_paired_wrenches | pass |
| P01_S01_2minWalk_03 | walking_no_correct_plate | 334 | 334/334 | outside_M2 | pass |
| P01_S01_2minWalk_04 | walking_assigned | 313 | 313/313 | no_paired_wrenches | pass |
| P01_S01_CalibrationTask_01 | CalibrationTask | 2245 | 2245/2245 | outside_M2 | pass |
| P01_S01_CalibrationTask_02 | calibration | 2452 | A calibration | — | — |
| P01_S01_CalibrationTask_03 | calibration | 2649 | A calibration | — | — |
| P01_S01_CalibrationTask_04 | CalibrationTask | 1720 | 1720/1720 | outside_M2 | pass |
| P01_S01_CalibrationTask_05 | CalibrationTask | 3830 | 3830/3830 | outside_M2 | pass |
| P01_S01_FastGait_01 | walking_no_correct_plate | 212 | 212/212 | outside_M2 | pass |
| P01_S01_FastGait_02 | walking_assigned | 206 | 206/206 | no_paired_wrenches | pass |
| P01_S01_Gait_01 | walking_assigned | 405 | 405/405 | no_paired_wrenches | pass |
| P01_S01_Gait_02 | walking_no_correct_plate | 338 | 338/338 | outside_M2 | pass |
| P01_S01_Gait_03 | walking_assigned | 372 | 372/372 | no_paired_wrenches | pass |
| P01_S01_Gait_04 | walking_no_correct_plate | 333 | 333/333 | outside_M2 | pass |
| P01_S01_Gait_05 | walking_assigned | 313 | 313/313 | no_paired_wrenches | pass |
| P01_S01_Gait_06 | walking_assigned | 286 | 286/286 | no_paired_wrenches | pass |
| P01_S01_Gait_07 | walking_assigned | 280 | 280/280 | no_paired_wrenches | pass |
| P01_S01_Gait_08 | walking_assigned | 334 | 334/334 | no_paired_wrenches | pass |
| P01_S01_Gait_09 | walking_assigned | 322 | 322/322 | no_paired_wrenches | pass |
| P01_S01_Gait_10 | walking_assigned | 326 | 326/326 | no_paired_wrenches | pass |
| P01_S01_Running_01 | running_no_correct_plate | 155 | 155/155 | outside_M2 | pass |
| P01_S01_Sitting_01 | chair_or_stool | 7374 | 7374/7374 | outside_M2 | pass |
| P01_S01_SlowGait_01 | walking_no_correct_plate | 571 | 571/571 | outside_M2 | pass |
| P01_S01_SlowGait_02 | walking_assigned | 491 | 491/491 | no_paired_wrenches | pass |
| P01_S01_Static_01 | static_no_plate | 50 | 50/50 | outside_M2 | pass |
| P01_S01_Synchronization_01 | insufficient_named_markers | 863 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P01_S01_Synchronization_02 | insufficient_named_markers | 402 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P01_S01_TUG_01 | chair_or_stool | 1013 | 1013/1013 | outside_M2 | pass |
| P01_S01_TUG_02 | chair_or_stool | 1303 | 1303/1303 | outside_M2 | pass |

</details>

<details><summary>grouvel/P02</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| P02_S01_2minWalk_01 | walking_assigned | 454 | 454/454 | no_paired_wrenches | pass |
| P02_S01_2minWalk_02 | walking_assigned | 408 | 408/408 | no_paired_wrenches | pass |
| P02_S01_CalibrationTask_01 | CalibrationTask | 2021 | 2021/2021 | outside_M2 | pass |
| P02_S01_CalibrationTask_02 | calibration | 3194 | A calibration | — | — |
| P02_S01_CalibrationTask_03 | calibration | 3266 | A calibration | — | — |
| P02_S01_CalibrationTask_04 | CalibrationTask | 2855 | 2855/2855 | outside_M2 | pass |
| P02_S01_CalibrationTask_05 | CalibrationTask | 4155 | 4155/4155 | outside_M2 | pass |
| P02_S01_FastGait_01 | walking_no_correct_plate | 301 | 301/301 | outside_M2 | pass |
| P02_S01_FastGait_02 | walking_no_correct_plate | 269 | 269/269 | outside_M2 | pass |
| P02_S01_Gait_01 | walking_no_correct_plate | 451 | 451/451 | outside_M2 | pass |
| P02_S01_Gait_02 | walking_assigned | 426 | 426/426 | no_paired_wrenches | pass |
| P02_S01_Gait_03 | walking_assigned | 420 | 420/420 | no_paired_wrenches | pass |
| P02_S01_Gait_04 | walking_assigned | 428 | 428/428 | no_paired_wrenches | pass |
| P02_S01_Gait_05 | walking_assigned | 408 | 408/408 | no_paired_wrenches | pass |
| P02_S01_Gait_06 | walking_assigned | 428 | 428/428 | no_paired_wrenches | pass |
| P02_S01_Gait_07 | walking_assigned | 398 | 398/398 | no_paired_wrenches | pass |
| P02_S01_Gait_08 | walking_assigned | 365 | 365/365 | no_paired_wrenches | pass |
| P02_S01_Gait_09 | walking_assigned | 541 | 541/541 | no_paired_wrenches | pass |
| P02_S01_Gait_10 | walking_assigned | 396 | 396/396 | no_paired_wrenches | pass |
| P02_S01_Running_01 | running_assigned | 173 | 173/173 | no_paired_wrenches | pass |
| P02_S01_Running_02 | running_assigned | 210 | 210/210 | no_paired_wrenches | pass |
| P02_S01_SitToStand_01 | chair_or_stool | 1167 | 1167/1167 | outside_M2 | gate_failure |
| P02_S01_Sitting_01 | chair_or_stool | 5852 | 5852/5852 | outside_M2 | pass |
| P02_S01_SlowGait_01 | walking_no_correct_plate | 697 | 697/697 | outside_M2 | pass |
| P02_S01_SlowGait_02 | walking_no_correct_plate | 526 | 526/526 | outside_M2 | pass |
| P02_S01_Static_01 | static_no_plate | 50 | 50/50 | outside_M2 | pass |
| P02_S01_Synchronization_01 | insufficient_named_markers | 431 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P02_S01_Synchronization_02 | Synchronization | 498 | 498/498 | outside_M2 | gate_failure |
| P02_S01_Synchronization_03 | insufficient_named_markers | 372 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P02_S01_TUG_01 | chair_or_stool | 1327 | 1327/1327 | outside_M2 | gate_failure |
| P02_S01_TUG_02 | chair_or_stool | 1840 | 1840/1840 | outside_M2 | pass |

</details>

<details><summary>grouvel/P03</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| P03_S01_CalibrationTask_01 | CalibrationTask | 1561 | 1561/1561 | outside_M2 | pass |
| P03_S01_CalibrationTask_02 | calibration | 2549 | A calibration | — | — |
| P03_S01_CalibrationTask_03 | calibration | 2977 | A calibration | — | — |
| P03_S01_CalibrationTask_04 | CalibrationTask | 2319 | 2319/2319 | outside_M2 | pass |
| P03_S01_CalibrationTask_05 | CalibrationTask | 3929 | 3929/3929 | outside_M2 | pass |
| P03_S01_FastGait_01 | walking_assigned | 194 | 194/194 | no_paired_wrenches | pass |
| P03_S01_FastGait_02 | walking_assigned | 201 | 201/201 | no_paired_wrenches | pass |
| P03_S01_Gait_01 | walking_assigned | 400 | 400/400 | no_paired_wrenches | pass |
| P03_S01_Gait_02 | walking_assigned | 382 | 382/382 | no_paired_wrenches | pass |
| P03_S01_Gait_03 | walking_assigned | 344 | 344/344 | no_paired_wrenches | pass |
| P03_S01_Gait_04 | walking_assigned | 346 | 346/346 | no_paired_wrenches | pass |
| P03_S01_Gait_05 | walking_assigned | 363 | 363/363 | no_paired_wrenches | pass |
| P03_S01_Gait_06 | walking_assigned | 343 | 343/343 | no_paired_wrenches | pass |
| P03_S01_Gait_07 | walking_no_correct_plate | 337 | 337/337 | outside_M2 | pass |
| P03_S01_Gait_08 | walking_assigned | 341 | 341/341 | no_paired_wrenches | pass |
| P03_S01_Running_01 | running_assigned | 110 | 110/110 | no_paired_wrenches | pass |
| P03_S01_Running_02 | running_no_correct_plate | 125 | 124/125 | outside_M2 | pass |
| P03_S01_SitToStand_01 | chair_or_stool | 741 | 741/741 | outside_M2 | pass |
| P03_S01_SitToStand_02 | chair_or_stool | 715 | 715/715 | outside_M2 | pass |
| P03_S01_Sitting_01 | chair_or_stool | 6401 | 6401/6401 | outside_M2 | pass |
| P03_S01_SlowGait_01 | walking_assigned | 904 | 904/904 | no_paired_wrenches | pass |
| P03_S01_SlowGait_02 | walking_assigned | 627 | 627/627 | no_paired_wrenches | pass |
| P03_S01_Static_01 | static_no_plate | 50 | 50/50 | outside_M2 | pass |
| P03_S01_Synchronization_01 | insufficient_named_markers | 368 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P03_S01_Synchronization_02 | Synchronization | 464 | 464/464 | outside_M2 | pass |
| P03_S01_Synchronization_03 | Synchronization | 440 | 440/440 | outside_M2 | gate_failure |
| P03_S01_Synchronization_04 | Synchronization | 249 | 249/249 | outside_M2 | gate_failure |
| P03_S01_Synchronization_05 | insufficient_named_markers | 540 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P03_S01_TUG_01 | chair_or_stool | 1075 | 1075/1075 | outside_M2 | pass |
| P03_S01_TUG_02 | chair_or_stool | 1093 | 1093/1093 | outside_M2 | pass |

</details>

<details><summary>grouvel/P04</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| P04_S01_2minWalk_01 | walking_assigned | 362 | 362/362 | no_paired_wrenches | pass |
| P04_S01_2minWalk_02 | walking_no_correct_plate | 366 | 366/366 | outside_M2 | pass |
| P04_S01_2minWalk_03 | walking_assigned | 347 | 347/347 | no_paired_wrenches | pass |
| P04_S01_CalibrationTask_01 | CalibrationTask | 1651 | 1651/1651 | outside_M2 | pass |
| P04_S01_CalibrationTask_02 | calibration | 2797 | A calibration | — | — |
| P04_S01_CalibrationTask_03 | calibration | 2596 | A calibration | — | — |
| P04_S01_CalibrationTask_04 | CalibrationTask | 2156 | 2156/2156 | outside_M2 | pass |
| P04_S01_CalibrationTask_05 | CalibrationTask | 4659 | 4659/4659 | outside_M2 | pass |
| P04_S01_FastGait_01 | walking_no_correct_plate | 244 | 244/244 | outside_M2 | pass |
| P04_S01_FastGait_02 | walking_assigned | 245 | 245/245 | no_paired_wrenches | pass |
| P04_S01_Gait_01 | walking_no_correct_plate | 378 | 378/378 | outside_M2 | pass |
| P04_S01_Gait_02 | walking_assigned | 355 | 355/355 | no_paired_wrenches | pass |
| P04_S01_Gait_03 | walking_assigned | 345 | 345/345 | no_paired_wrenches | pass |
| P04_S01_Gait_04 | walking_assigned | 372 | 372/372 | no_paired_wrenches | pass |
| P04_S01_Gait_05 | walking_no_correct_plate | 340 | 340/340 | outside_M2 | pass |
| P04_S01_Gait_06 | walking_assigned | 307 | 307/307 | no_paired_wrenches | pass |
| P04_S01_Gait_07 | walking_assigned | 339 | 339/339 | no_paired_wrenches | pass |
| P04_S01_Gait_08 | walking_assigned | 363 | 363/363 | no_paired_wrenches | pass |
| P04_S01_Gait_09 | walking_assigned | 360 | 360/360 | no_paired_wrenches | pass |
| P04_S01_Gait_10 | walking_no_correct_plate | 350 | 350/350 | outside_M2 | pass |
| P04_S01_Gait_11 | walking_no_correct_plate | 350 | 350/350 | outside_M2 | pass |
| P04_S01_Gait_12 | walking_no_correct_plate | 330 | 330/330 | outside_M2 | pass |
| P04_S01_Running_01 | running_assigned | 184 | 184/184 | no_paired_wrenches | pass |
| P04_S01_Running_02 | running_no_correct_plate | 148 | 148/148 | outside_M2 | pass |
| P04_S01_SitToStand_01 | chair_or_stool | 946 | 946/946 | outside_M2 | pass |
| P04_S01_SitToStand_02 | chair_or_stool | 954 | 954/954 | outside_M2 | pass |
| P04_S01_Sitting_01 | chair_or_stool | 6245 | 6245/6245 | outside_M2 | pass |
| P04_S01_SlowGait_01 | walking_assigned | 611 | 611/611 | no_paired_wrenches | pass |
| P04_S01_SlowGait_02 | walking_assigned | 601 | 601/601 | no_paired_wrenches | pass |
| P04_S01_Static_01 | static_no_plate | 50 | 50/50 | outside_M2 | pass |
| P04_S01_Synchronization_01 | insufficient_named_markers | 323 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P04_S01_Synchronization_02 | Synchronization | 528 | 528/528 | outside_M2 | pass |
| P04_S01_Synchronization_03 | Synchronization | 349 | 349/349 | outside_M2 | pass |
| P04_S01_Synchronization_04 | Synchronization | 335 | 335/335 | outside_M2 | pass |
| P04_S01_Synchronization_05 | insufficient_named_markers | 336 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P04_S01_TUG_01 | chair_or_stool | 1166 | 1166/1166 | outside_M2 | pass |
| P04_S01_TUG_02 | chair_or_stool | 1555 | 1555/1555 | outside_M2 | pass |

</details>

<details><summary>grouvel/P05</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| P05_S01_2minWalk_01 | walking_assigned | 331 | 331/331 | no_paired_wrenches | pass |
| P05_S01_2minWalk_02 | walking_assigned | 301 | 301/301 | no_paired_wrenches | pass |
| P05_S01_2minWalk_03 | walking_no_correct_plate | 261 | 261/261 | outside_M2 | pass |
| P05_S01_CalibrationTask_01 | CalibrationTask | 1412 | 1412/1412 | outside_M2 | pass |
| P05_S01_CalibrationTask_02 | calibration | 2232 | A calibration | — | — |
| P05_S01_CalibrationTask_03 | calibration | 1679 | A calibration | — | — |
| P05_S01_CalibrationTask_04 | CalibrationTask | 1484 | 1484/1484 | outside_M2 | pass |
| P05_S01_CalibrationTask_05 | CalibrationTask | 3064 | 3064/3064 | outside_M2 | pass |
| P05_S01_FastGait_01 | walking_no_correct_plate | 208 | 208/208 | outside_M2 | pass |
| P05_S01_FastGait_02 | walking_assigned | 205 | 205/205 | no_paired_wrenches | pass |
| P05_S01_Gait_01 | walking_assigned | 333 | 333/333 | no_paired_wrenches | pass |
| P05_S01_Gait_02 | walking_assigned | 332 | 332/332 | no_paired_wrenches | pass |
| P05_S01_Gait_03 | walking_assigned | 320 | 320/320 | no_paired_wrenches | pass |
| P05_S01_Gait_04 | walking_assigned | 305 | 305/305 | no_paired_wrenches | pass |
| P05_S01_Gait_05 | walking_no_correct_plate | 312 | 312/312 | outside_M2 | pass |
| P05_S01_Gait_06 | walking_assigned | 307 | 307/307 | no_paired_wrenches | pass |
| P05_S01_Gait_07 | walking_assigned | 310 | 310/310 | no_paired_wrenches | pass |
| P05_S01_Gait_08 | walking_assigned | 323 | 323/323 | no_paired_wrenches | pass |
| P05_S01_Gait_09 | walking_assigned | 324 | 324/324 | no_paired_wrenches | pass |
| P05_S01_Gait_10 | walking_assigned | 335 | 335/335 | no_paired_wrenches | pass |
| P05_S01_Gait_11 | walking_assigned | 290 | 290/290 | no_paired_wrenches | pass |
| P05_S01_Gait_12 | walking_no_correct_plate | 280 | 280/280 | outside_M2 | pass |
| P05_S01_Running_01 | running_assigned | 202 | 202/202 | no_paired_wrenches | pass |
| P05_S01_Running_02 | running_assigned | 199 | 199/199 | no_paired_wrenches | pass |
| P05_S01_SitToStand_01 | chair_or_stool | 829 | 829/829 | outside_M2 | pass |
| P05_S01_Sitting_01 | chair_or_stool | 6992 | 6992/6992 | outside_M2 | pass |
| P05_S01_SlowGait_01 | walking_assigned | 498 | 498/498 | no_paired_wrenches | pass |
| P05_S01_SlowGait_02 | walking_assigned | 506 | 506/506 | no_paired_wrenches | pass |
| P05_S01_Static_01 | static_no_plate | 50 | 50/50 | outside_M2 | pass |
| P05_S01_Synchronization_01 | insufficient_named_markers | 292 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P05_S01_Synchronization_02 | Synchronization | 310 | 310/310 | outside_M2 | pass |
| P05_S01_Synchronization_03 | Synchronization | 584 | 584/584 | outside_M2 | gate_failure |
| P05_S01_Synchronization_04 | Synchronization | 389 | 385/389 | outside_M2 | gate_failure |
| P05_S01_Synchronization_05 | insufficient_named_markers | 431 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P05_S01_TUG_01 | chair_or_stool | 878 | 878/878 | outside_M2 | pass |
| P05_S01_TUG_02 | chair_or_stool | 1278 | 1278/1278 | outside_M2 | pass |

</details>

<details><summary>grouvel/P06</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| P06_S01_2minWalk_01 | walking_no_correct_plate | 225 | 225/225 | outside_M2 | pass |
| P06_S01_2minWalk_02 | walking_no_correct_plate | 282 | 282/282 | outside_M2 | pass |
| P06_S01_2minWalk_03 | walking_assigned | 262 | 262/262 | no_paired_wrenches | pass |
| P06_S01_CalibrationTask_01 | CalibrationTask | 1827 | 1827/1827 | outside_M2 | pass |
| P06_S01_CalibrationTask_02 | calibration | 3287 | A calibration | — | — |
| P06_S01_CalibrationTask_03 | calibration | 2584 | A calibration | — | — |
| P06_S01_CalibrationTask_04 | CalibrationTask | 2962 | 2962/2962 | outside_M2 | pass |
| P06_S01_CalibrationTask_05 | CalibrationTask | 4651 | 4651/4651 | outside_M2 | pass |
| P06_S01_FastGait_01 | walking_assigned | 244 | 244/244 | no_paired_wrenches | pass |
| P06_S01_FastGait_02 | walking_assigned | 170 | 170/170 | no_paired_wrenches | pass |
| P06_S01_Gait_01 | walking_assigned | 303 | 303/303 | no_paired_wrenches | pass |
| P06_S01_Gait_02 | walking_assigned | 306 | 306/306 | no_paired_wrenches | pass |
| P06_S01_Gait_03 | walking_assigned | 309 | 309/309 | no_paired_wrenches | pass |
| P06_S01_Gait_04 | walking_assigned | 287 | 287/287 | no_paired_wrenches | pass |
| P06_S01_Gait_05 | walking_assigned | 319 | 319/319 | no_paired_wrenches | pass |
| P06_S01_Gait_06 | walking_assigned | 273 | 273/273 | no_paired_wrenches | pass |
| P06_S01_Gait_07 | walking_assigned | 336 | 336/336 | no_paired_wrenches | pass |
| P06_S01_Gait_08 | walking_assigned | 314 | 314/314 | no_paired_wrenches | pass |
| P06_S01_Gait_09 | walking_assigned | 309 | 309/309 | no_paired_wrenches | pass |
| P06_S01_Gait_10 | walking_assigned | 289 | 289/289 | no_paired_wrenches | pass |
| P06_S01_Running_01 | running_assigned | 185 | 185/185 | no_paired_wrenches | pass |
| P06_S01_Running_02 | running_assigned | 159 | 159/159 | no_paired_wrenches | pass |
| P06_S01_SitToStand_01 | chair_or_stool | 1124 | 1124/1124 | outside_M2 | pass |
| P06_S01_SitToStand_02 | chair_or_stool | 809 | 809/809 | outside_M2 | gate_failure |
| P06_S01_Sitting_01 | chair_or_stool | 6875 | 6875/6875 | outside_M2 | pass |
| P06_S01_SlowGait_01 | walking_assigned | 674 | 674/674 | no_paired_wrenches | pass |
| P06_S01_SlowGait_02 | walking_no_correct_plate | 540 | 540/540 | outside_M2 | pass |
| P06_S01_Static_01 | static_no_plate | 50 | 50/50 | outside_M2 | pass |
| P06_S01_Synchronization_01 | insufficient_named_markers | 336 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P06_S01_Synchronization_02 | Synchronization | 260 | 260/260 | outside_M2 | pass |
| P06_S01_Synchronization_03 | Synchronization | 206 | 206/206 | outside_M2 | pass |
| P06_S01_Synchronization_04 | Synchronization | 202 | 202/202 | outside_M2 | pass |
| P06_S01_Synchronization_05 | insufficient_named_markers | 362 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P06_S01_TUG_01 | chair_or_stool | 961 | 961/961 | outside_M2 | pass |
| P06_S01_TUG_02 | chair_or_stool | 1144 | 1144/1144 | outside_M2 | pass |

</details>

<details><summary>grouvel/P07</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| P07_S01_2minWalk_01 | walking_assigned | 292 | 292/292 | no_paired_wrenches | pass |
| P07_S01_2minWalk_02 | walking_assigned | 273 | 273/273 | no_paired_wrenches | pass |
| P07_S01_2minWalk_03 | walking_assigned | 287 | 287/287 | no_paired_wrenches | pass |
| P07_S01_CalibrationTask_01 | CalibrationTask | 1826 | 1826/1826 | outside_M2 | pass |
| P07_S01_CalibrationTask_02 | calibration | 2514 | A calibration | — | — |
| P07_S01_CalibrationTask_03 | calibration | 2285 | A calibration | — | — |
| P07_S01_CalibrationTask_04 | CalibrationTask | 2051 | 2051/2051 | outside_M2 | pass |
| P07_S01_CalibrationTask_05 | CalibrationTask | 3779 | 3779/3779 | outside_M2 | pass |
| P07_S01_FastGait_01 | walking_assigned | 217 | 217/217 | no_paired_wrenches | pass |
| P07_S01_FastGait_02 | walking_assigned | 215 | 215/215 | no_paired_wrenches | pass |
| P07_S01_Gait_01 | walking_assigned | 270 | 270/270 | no_paired_wrenches | pass |
| P07_S01_Gait_02 | walking_assigned | 299 | 299/299 | no_paired_wrenches | pass |
| P07_S01_Gait_03 | walking_assigned | 272 | 272/272 | no_paired_wrenches | pass |
| P07_S01_Gait_04 | walking_no_correct_plate | 235 | 235/235 | outside_M2 | pass |
| P07_S01_Gait_05 | walking_assigned | 290 | 290/290 | no_paired_wrenches | pass |
| P07_S01_Gait_06 | walking_assigned | 247 | 247/247 | no_paired_wrenches | pass |
| P07_S01_Gait_07 | walking_assigned | 265 | 265/265 | no_paired_wrenches | pass |
| P07_S01_Gait_08 | walking_assigned | 251 | 251/251 | no_paired_wrenches | pass |
| P07_S01_Running_01 | running_assigned | 132 | 132/132 | no_paired_wrenches | pass |
| P07_S01_Running_02 | running_assigned | 134 | 134/134 | no_paired_wrenches | pass |
| P07_S01_SitToStand_01 | chair_or_stool | 673 | 673/673 | outside_M2 | gate_failure |
| P07_S01_SitToStand_02 | chair_or_stool | 775 | 775/775 | outside_M2 | gate_failure |
| P07_S01_Sitting_01 | chair_or_stool | 6787 | 6787/6787 | outside_M2 | pass |
| P07_S01_SlowGait_01 | walking_assigned | 530 | 530/530 | no_paired_wrenches | pass |
| P07_S01_SlowGait_02 | walking_no_correct_plate | 459 | 459/459 | outside_M2 | pass |
| P07_S01_Static_01 | static_no_plate | 50 | 50/50 | outside_M2 | pass |
| P07_S01_Synchronization_01 | insufficient_named_markers | 359 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P07_S01_Synchronization_02 | Synchronization | 582 | 582/582 | outside_M2 | gate_failure |
| P07_S01_Synchronization_03 | Synchronization | 605 | 605/605 | outside_M2 | gate_failure |
| P07_S01_Synchronization_04 | Synchronization | 549 | 549/549 | outside_M2 | gate_failure |
| P07_S01_Synchronization_05 | insufficient_named_markers | 361 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P07_S01_TUG_01 | chair_or_stool | 1052 | 1052/1052 | outside_M2 | pass |
| P07_S01_TUG_02 | chair_or_stool | 1214 | 1214/1214 | outside_M2 | pass |

</details>

<details><summary>grouvel/P08</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| P08_S01_2minWalk_01 | walking_assigned | 343 | 343/343 | no_paired_wrenches | pass |
| P08_S01_2minWalk_02 | walking_assigned | 322 | 322/322 | no_paired_wrenches | pass |
| P08_S01_2minWalk_03 | walking_assigned | 330 | 330/330 | no_paired_wrenches | pass |
| P08_S01_CalibrationTask_01 | CalibrationTask | 2081 | 2081/2081 | outside_M2 | pass |
| P08_S01_CalibrationTask_02 | calibration | 2704 | A calibration | — | — |
| P08_S01_CalibrationTask_03 | calibration | 2315 | A calibration | — | — |
| P08_S01_CalibrationTask_04 | CalibrationTask | 2930 | 2930/2930 | outside_M2 | pass |
| P08_S01_CalibrationTask_05 | CalibrationTask | 5056 | 5056/5056 | outside_M2 | pass |
| P08_S01_FastGait_01 | walking_no_correct_plate | 217 | 217/217 | outside_M2 | pass |
| P08_S01_FastGait_02 | walking_no_correct_plate | 218 | 218/218 | outside_M2 | pass |
| P08_S01_Gait_01 | walking_assigned | 308 | 308/308 | no_paired_wrenches | pass |
| P08_S01_Gait_02 | walking_assigned | 333 | 333/333 | no_paired_wrenches | pass |
| P08_S01_Gait_03 | walking_assigned | 321 | 321/321 | no_paired_wrenches | pass |
| P08_S01_Gait_04 | walking_assigned | 329 | 329/329 | no_paired_wrenches | pass |
| P08_S01_Gait_05 | walking_assigned | 296 | 296/296 | no_paired_wrenches | pass |
| P08_S01_Gait_06 | walking_assigned | 318 | 318/318 | no_paired_wrenches | pass |
| P08_S01_Gait_07 | walking_assigned | 321 | 321/321 | no_paired_wrenches | pass |
| P08_S01_Gait_08 | walking_assigned | 280 | 280/280 | no_paired_wrenches | pass |
| P08_S01_Running_01 | running_assigned | 126 | 126/126 | no_paired_wrenches | pass |
| P08_S01_Running_02 | running_no_correct_plate | 115 | 115/115 | outside_M2 | pass |
| P08_S01_SitToStand_01 | chair_or_stool | 615 | 615/615 | outside_M2 | pass |
| P08_S01_SitToStand_02 | chair_or_stool | 688 | 688/688 | outside_M2 | pass |
| P08_S01_Sitting_01 | chair_or_stool | 5907 | 5907/5907 | outside_M2 | pass |
| P08_S01_SlowGait_01 | walking_assigned | 595 | 595/595 | no_paired_wrenches | pass |
| P08_S01_SlowGait_02 | walking_no_correct_plate | 435 | 435/435 | outside_M2 | pass |
| P08_S01_Static_01 | static_no_plate | 50 | 50/50 | outside_M2 | pass |
| P08_S01_Synchronization_01 | insufficient_named_markers | 309 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P08_S01_Synchronization_02 | Synchronization | 551 | 551/551 | outside_M2 | gate_failure |
| P08_S01_Synchronization_03 | Synchronization | 636 | 636/636 | outside_M2 | gate_failure |
| P08_S01_Synchronization_04 | Synchronization | 448 | 427/448 | outside_M2 | gate_failure |
| P08_S01_Synchronization_05 | insufficient_named_markers | 341 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P08_S01_TUG_01 | chair_or_stool | 1111 | 1111/1111 | outside_M2 | pass |
| P08_S01_TUG_02 | chair_or_stool | 1336 | 1336/1336 | outside_M2 | pass |

</details>

<details><summary>grouvel/P09</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| P09_S01_2minWalk_01 | walking_no_correct_plate | 338 | 338/338 | outside_M2 | pass |
| P09_S01_2minWalk_02 | walking_no_correct_plate | 311 | 311/311 | outside_M2 | pass |
| P09_S01_2minWalk_03 | walking_no_correct_plate | 323 | 323/323 | outside_M2 | pass |
| P09_S01_CalibrationTask_01 | CalibrationTask | 1214 | 1214/1214 | outside_M2 | pass |
| P09_S01_CalibrationTask_02 | calibration | 2069 | A calibration | — | — |
| P09_S01_CalibrationTask_03 | calibration | 2290 | A calibration | — | — |
| P09_S01_CalibrationTask_04 | CalibrationTask | 2022 | 2022/2022 | outside_M2 | pass |
| P09_S01_CalibrationTask_05 | CalibrationTask | 4482 | 4482/4482 | outside_M2 | pass |
| P09_S01_FastGait_01 | walking_assigned | 170 | 170/170 | no_paired_wrenches | pass |
| P09_S01_FastGait_02 | walking_no_correct_plate | 190 | 190/190 | outside_M2 | pass |
| P09_S01_Gait_01 | walking_assigned | 265 | 265/265 | no_paired_wrenches | pass |
| P09_S01_Gait_02 | walking_assigned | 265 | 265/265 | no_paired_wrenches | pass |
| P09_S01_Gait_03 | walking_assigned | 325 | 325/325 | no_paired_wrenches | pass |
| P09_S01_Gait_04 | walking_assigned | 276 | 276/276 | no_paired_wrenches | pass |
| P09_S01_Gait_05 | walking_assigned | 318 | 318/318 | no_paired_wrenches | pass |
| P09_S01_Gait_06 | walking_assigned | 297 | 297/297 | no_paired_wrenches | pass |
| P09_S01_Gait_07 | walking_assigned | 305 | 305/305 | no_paired_wrenches | pass |
| P09_S01_Gait_08 | walking_assigned | 285 | 285/285 | no_paired_wrenches | pass |
| P09_S01_Gait_09 | walking_assigned | 307 | 307/307 | no_paired_wrenches | pass |
| P09_S01_Gait_10 | walking_assigned | 291 | 291/291 | no_paired_wrenches | pass |
| P09_S01_Gait_11 | walking_assigned | 285 | 285/285 | no_paired_wrenches | pass |
| P09_S01_Gait_12 | walking_assigned | 300 | 300/300 | no_paired_wrenches | pass |
| P09_S01_Running_01 | running_assigned | 141 | 141/141 | no_paired_wrenches | pass |
| P09_S01_Running_02 | running_assigned | 109 | 109/109 | no_paired_wrenches | pass |
| P09_S01_SitToStand_01 | chair_or_stool | 2284 | 2284/2284 | outside_M2 | pass |
| P09_S01_SitToStand_02 | chair_or_stool | 914 | 914/914 | outside_M2 | gate_failure |
| P09_S01_Sitting_01 | chair_or_stool | 7985 | 7985/7985 | outside_M2 | pass |
| P09_S01_SlowGait_01 | walking_assigned | 931 | 931/931 | no_paired_wrenches | pass |
| P09_S01_SlowGait_02 | walking_assigned | 738 | 738/738 | no_paired_wrenches | pass |
| P09_S01_Static_01 | static_no_plate | 50 | 50/50 | outside_M2 | pass |
| P09_S01_Synchronization_01 | insufficient_named_markers | 298 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P09_S01_Synchronization_02 | Synchronization | 546 | 546/546 | outside_M2 | gate_failure |
| P09_S01_Synchronization_03 | Synchronization | 437 | 437/437 | outside_M2 | gate_failure |
| P09_S01_Synchronization_04 | Synchronization | 482 | 482/482 | outside_M2 | gate_failure |
| P09_S01_Synchronization_05 | insufficient_named_markers | 182 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P09_S01_TUG_01 | chair_or_stool | 1147 | 1147/1147 | outside_M2 | pass |
| P09_S01_TUG_02 | chair_or_stool | 1325 | 1325/1325 | outside_M2 | pass |

</details>

<details><summary>grouvel/P10</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| P10_S01_2minWalk_01 | walking_assigned | 306 | 306/306 | no_paired_wrenches | pass |
| P10_S01_2minWalk_02 | walking_no_correct_plate | 297 | 297/297 | outside_M2 | pass |
| P10_S01_2minWalk_03 | walking_no_correct_plate | 345 | 345/345 | outside_M2 | pass |
| P10_S01_CalibrationTask_01 | CalibrationTask | 1883 | 1883/1883 | outside_M2 | pass |
| P10_S01_CalibrationTask_02 | calibration | 3862 | A calibration | — | — |
| P10_S01_CalibrationTask_03 | calibration | 2871 | A calibration | — | — |
| P10_S01_CalibrationTask_04 | CalibrationTask | 2991 | 2991/2991 | outside_M2 | pass |
| P10_S01_CalibrationTask_05 | CalibrationTask | 4398 | 4398/4398 | outside_M2 | pass |
| P10_S01_Gait_01 | walking_assigned | 327 | 327/327 | no_paired_wrenches | pass |
| P10_S01_Gait_02 | walking_assigned | 296 | 296/296 | no_paired_wrenches | pass |
| P10_S01_Gait_03 | walking_assigned | 332 | 332/332 | no_paired_wrenches | pass |
| P10_S01_Gait_04 | walking_assigned | 308 | 308/308 | no_paired_wrenches | pass |
| P10_S01_Gait_05 | walking_assigned | 311 | 311/311 | no_paired_wrenches | pass |
| P10_S01_Gait_06 | walking_assigned | 279 | 279/279 | no_paired_wrenches | pass |
| P10_S01_Gait_07 | walking_no_correct_plate | 313 | 313/313 | outside_M2 | pass |
| P10_S01_Gait_08 | walking_no_correct_plate | 279 | 279/279 | outside_M2 | pass |
| P10_S01_Gait_09 | walking_assigned | 283 | 283/283 | no_paired_wrenches | pass |
| P10_S01_Gait_10 | walking_no_correct_plate | 338 | 338/338 | outside_M2 | pass |
| P10_S01_Gait_11 | walking_assigned | 304 | 304/304 | no_paired_wrenches | pass |
| P10_S01_Gait_12 | walking_assigned | 270 | 270/270 | no_paired_wrenches | pass |
| P10_S01_Running_01 | running_assigned | 116 | 116/116 | no_paired_wrenches | pass |
| P10_S01_Running_02 | running_assigned | 136 | 136/136 | no_paired_wrenches | pass |
| P10_S01_SitToStand_01 | chair_or_stool | 1050 | 1050/1050 | outside_M2 | gate_failure |
| P10_S01_SitToStand_02 | chair_or_stool | 899 | 899/899 | outside_M2 | gate_failure |
| P10_S01_Sitting_01 | chair_or_stool | 6050 | 6050/6050 | outside_M2 | pass |
| P10_S01_SlowGait_01 | walking_assigned | 435 | 435/435 | no_paired_wrenches | pass |
| P10_S01_SlowGait_02 | walking_no_correct_plate | 409 | 409/409 | outside_M2 | pass |
| P10_S01_Static_01 | static_no_plate | 50 | 50/50 | outside_M2 | pass |
| P10_S01_Synchronization_01 | insufficient_named_markers | 324 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P10_S01_Synchronization_02 | Synchronization | 442 | 442/442 | outside_M2 | gate_failure |
| P10_S01_Synchronization_03 | Synchronization | 610 | 610/610 | outside_M2 | gate_failure |
| P10_S01_Synchronization_04 | Synchronization | 480 | 480/480 | outside_M2 | gate_failure |
| P10_S01_Synchronization_05 | insufficient_named_markers | 294 | insufficient_named_markers | outside_M2 | insufficient_named_markers |
| P10_S01_TUG_01 | chair_or_stool | 913 | 913/913 | outside_M2 | gate_failure |
| P10_S01_TUG_02 | chair_or_stool | 1188 | 1188/1188 | outside_M2 | gate_failure |

</details>

<details><summary>laas/kv</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| kv01_PKFC | parkour_PKFC | 572 | 572/572 | mass_unavailable | mass_unavailable |
| kv01_PKLP | calibration | 395 | A calibration | — | — |
| kv01_PKLT | calibration | 598 | A calibration | — | — |
| kv02_PKLP | parkour_PKLP | 657 | 657/657 | mass_unavailable | mass_unavailable |
| kv03_PKLP | parkour_PKLP | 729 | 729/729 | mass_unavailable | mass_unavailable |
| kv03_PKLT | parkour_PKLT | 496 | 496/496 | mass_unavailable | mass_unavailable |
| kv04_PKLP | parkour_PKLP | 897 | 897/897 | mass_unavailable | mass_unavailable |
| kv05_PKLP | parkour_PKLP | 743 | 743/743 | mass_unavailable | mass_unavailable |
| kv05_PKLT | parkour_PKLT | 725 | 725/725 | mass_unavailable | mass_unavailable |
| kv06_PKLP | parkour_PKLP | 1014 | 1014/1014 | mass_unavailable | mass_unavailable |
| kv06_PKLT | parkour_PKLT | 930 | 930/930 | mass_unavailable | mass_unavailable |
| kv10_PKLT | parkour_PKLT | 917 | 917/917 | mass_unavailable | mass_unavailable |
| kv15_PKLT | parkour_PKLT | 1633 | 1633/1633 | mass_unavailable | mass_unavailable |

</details>

<details><summary>laas/mu</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| mu01_PKLT | calibration | 2302 | A calibration | — | — |
| mu01_PKRY | parkour_PKRY | 1076 | 1076/1076 | mass_unavailable | mass_unavailable |
| mu02_PKLP | calibration | 3068 | A calibration | — | — |
| mu02_PKLT | parkour_PKLT | 1782 | 1782/1782 | mass_unavailable | mass_unavailable |
| mu02_PKRY | parkour_PKRY | 978 | 978/978 | mass_unavailable | mass_unavailable |
| mu03_PKLP | parkour_PKLP | 2912 | 2912/2912 | mass_unavailable | mass_unavailable |
| mu03_PKRY | parkour_PKRY | 1513 | 1513/1513 | mass_unavailable | mass_unavailable |
| mu04_PKLP | parkour_PKLP | 2871 | 2871/2871 | mass_unavailable | mass_unavailable |
| mu04_PKLT | parkour_PKLT | 2217 | 2001/2217 | mass_unavailable | mass_unavailable |
| mu05_PKFC | parkour_PKFC | 3268 | 3268/3268 | mass_unavailable | mass_unavailable |
| mu09_PKLP | parkour_PKLP | 2499 | 2499/2499 | mass_unavailable | mass_unavailable |
| mu11_PKFC | parkour_PKFC | 1729 | 1729/1729 | mass_unavailable | mass_unavailable |
| mu20_PKLT | parkour_PKLT | 1724 | 1724/1724 | mass_unavailable | mass_unavailable |

</details>

<details><summary>laas/pu</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| pu02_PKLP | calibration | 2144 | A calibration | — | — |
| pu02_PKLT | calibration | 1864 | A calibration | — | — |
| pu02_PKRY | parkour_PKRY | 1118 | 1118/1118 | mass_unavailable | mass_unavailable |
| pu03_PKLP | parkour_PKLP | 1976 | 1976/1976 | mass_unavailable | mass_unavailable |
| pu03_PKLT | parkour_PKLT | 1572 | 1572/1572 | mass_unavailable | mass_unavailable |
| pu03_PKRY | insufficient_named_markers | 383 | insufficient_named_markers | mass_unavailable | mass_unavailable |
| pu04_PKLP | parkour_PKLP | 1844 | 1844/1844 | mass_unavailable | mass_unavailable |
| pu04_PKLT | parkour_PKLT | 1438 | 1438/1438 | mass_unavailable | mass_unavailable |
| pu04_PKRY | parkour_PKRY | 1095 | 1095/1095 | mass_unavailable | mass_unavailable |

</details>

<details><summary>laas/sv</summary>

| Recording | Stratum | Frames | Native K | M2 | Native M3 |
|---|---|---:|---|---|---|
| sv01_PKFC | parkour_PKFC | 718 | 718/718 | mass_unavailable | mass_unavailable |
| sv01_PKLP | calibration | 808 | A calibration | — | — |
| sv01_PKMT | parkour_PKMT | 518 | 518/518 | mass_unavailable | mass_unavailable |
| sv01_PKRY | parkour_PKRY | 643 | 643/643 | mass_unavailable | mass_unavailable |
| sv02_PKFC | parkour_PKFC | 648 | 648/648 | mass_unavailable | mass_unavailable |
| sv02_PKLP | parkour_PKLP | 132 | 9/132 | mass_unavailable | mass_unavailable |
| sv02_PKLT | calibration | 1715 | A calibration | — | — |
| sv03_PKFC | parkour_PKFC | 762 | 762/762 | mass_unavailable | mass_unavailable |
| sv03_PKLP | parkour_PKLP | 616 | 616/616 | mass_unavailable | mass_unavailable |
| sv03_PKLT | parkour_PKLT | 1637 | 1637/1637 | mass_unavailable | mass_unavailable |
| sv03_PKMT | parkour_PKMT | 592 | 592/592 | mass_unavailable | mass_unavailable |
| sv03_PKRY | parkour_PKRY | 450 | 450/450 | mass_unavailable | mass_unavailable |
| sv04_PKFC | parkour_PKFC | 647 | 647/647 | mass_unavailable | mass_unavailable |
| sv04_PKLT | parkour_PKLT | 1661 | 1661/1661 | mass_unavailable | mass_unavailable |
| sv04_PKMT | parkour_PKMT | 601 | 601/601 | mass_unavailable | mass_unavailable |
| sv04_PKRY | parkour_PKRY | 913 | 913/913 | mass_unavailable | mass_unavailable |
| sv05_PKFC | parkour_PKFC | 724 | 724/724 | mass_unavailable | mass_unavailable |
| sv05_PKLP | parkour_PKLP | 695 | 695/695 | mass_unavailable | mass_unavailable |
| sv05_PKLT | parkour_PKLT | 920 | 920/920 | mass_unavailable | mass_unavailable |
| sv05_PKMT | parkour_PKMT | 706 | 706/706 | mass_unavailable | mass_unavailable |
| sv06_PKFC | parkour_PKFC | 873 | 873/873 | mass_unavailable | mass_unavailable |
| sv06_PKLP | parkour_PKLP | 574 | 574/574 | mass_unavailable | mass_unavailable |
| sv06_PKLT | parkour_PKLT | 1215 | 1215/1215 | mass_unavailable | mass_unavailable |
| sv06_PKMT | parkour_PKMT | 563 | 563/563 | mass_unavailable | mass_unavailable |
| sv06_PKRY | parkour_PKRY | 413 | 413/413 | mass_unavailable | mass_unavailable |
| sv07_PKMT | parkour_PKMT | 605 | 605/605 | mass_unavailable | mass_unavailable |
| sv07_PKRY | parkour_PKRY | 446 | 446/446 | mass_unavailable | mass_unavailable |
| sv08_PKLP | parkour_PKLP | 443 | 443/443 | mass_unavailable | mass_unavailable |
| sv09_PKLT | parkour_PKLT | 758 | 758/758 | mass_unavailable | mass_unavailable |
| sv10_PKRY | parkour_PKRY | 402 | 402/402 | mass_unavailable | mass_unavailable |

</details>
