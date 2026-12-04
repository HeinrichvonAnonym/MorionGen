# Grouvel 2023 forceplate transfer with a model-foot contact envelope

Downstream outcome-blind cross-lab transfer (Grouvel 2023) under Model-Foot Contact Envelope (non-optical foot hull; zero forceplate peeking; zero core solver edits)

The primary walking cohort yielded 122/126 recordings with paired force data. The equal-trial mean p95 L5/S1 compression error was **10.58%** across 122 walking pairs. The preregistered <1% test failed. The running estimate was 8.30% across 13 pairs. These errors compare two model estimates of lumbar load. Only the external wrench has a forceplate reference.

## Cohort and force attribution

All 141 assigned recordings from P01–P10 entered the extension. The primary optical-shoe analysis required eight markers and recorded X/M2/M1 as N/A. Here, the frozen anatomy loader transformed scaled calcaneus and toe meshes into each calcaneus’s neutral local frame. Each foot had a 23-vertex convex XZ outline at its minimum local height. Construction used no static markers, dynamic frames or force data. The pre-registration records all 10 model and hull hashes.

The source-assigned side, a normal force above 20 N, model clearance at most 20 mm, and complete containment on one plate at both optical brackets had to agree for every loaded plate and modeled contact. A missed or ambiguous contact discarded the tick. A 10 Hz low-pass operated within eligible, stable assignments. J and the reference shared exact 250 Hz ticks after the frozen edge trim. Coverage therefore describes attributable portions of stance under this contact model.

| Cohort | Roster | X pairs | Paired / total 250 Hz ticks | Paired ticks (%) | M2 pairs | M2 ticks (10 Hz) |
| --- | --- | --- | --- | --- | --- | --- |
| Walking | 126 | 122 | 10,196 / 109,069 | 9.35% | 122 | 404 |
| Running | 15 | 14 | 879 / 5,763 | 15.25% | 13 | 36 |

Among native ticks with any plate above 20 N, walking retained 23.36%, running retained 46.99%. The force statistics condition on a geometry check that uses the same hull as J. They cannot establish whole-stride accuracy.

Every 1,000 Hz source tick has one mutually exclusive disposition. The JSON ledger also retains all 141 recording IDs, including empty comparisons. The paired archives give each sample’s reason code and candidate plate-to-foot assignments.

| Native sample disposition | Walking | Running |
| --- | --- | --- |
| accepted | 40,756 | 3,587 |
| bad clock or kinematics | 1,260 | 150 |
| nonfinite forces | 0 | 0 |
| contact transition | 25,730 | 1,500 |
| negative normal | 3,696 | 1,611 |
| no loaded plate | 242,848 | 13,262 |
| ambiguous or unassigned loaded plate | 100,724 | 3,030 |
| missing or duplicate foot support | 22,146 | 20 |
| record sign conflict | 0 | 0 |
| Total | 437,160 | 23,160 |

## X · External force and center of pressure

Vector GRF RMSE and correlations pool paired frames by foot. AP and ML follow fixed laboratory axes in both travel directions. CoP RMS uses loaded reference frames above 0.05 BW with a defined predicted CoP. The final column shows how many reference-loaded frames met that condition.

| Cohort | Foot | GRF RMSE (N) | GRF RMSE (BW) | r vertical | r AP | r ML | CoP RMS (mm) | CoP defined / loaded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Walking | left | 79.17 | 0.1258 | 0.983 | 0.834 | -0.691 | 169.73 | 5,788 / 5,788 |
| Walking | right | 64.19 | 0.0963 | 0.993 | 0.870 | -0.741 | 161.86 | 4,922 / 4,922 |
| Running | left | 160.07 | 0.2274 | 0.986 | 0.660 | -0.386 | 190.13 | 512 / 512 |
| Running | right | 94.56 | 0.1546 | 0.992 | 0.871 | -0.593 | 197.42 | 362 / 362 |

Vertical force correlations exceeded 0.98 for both feet in both cohorts. Mediolateral correlations were negative on both sides, and planar CoP RMS ranged from 162 to 197 mm. The registered reference signs and coordinate transform were used throughout.

Using the worse foot within each trial and weighting trials equally, GRF RMSE was **0.1312 BW** for walking and **0.2431 BW** for running. The registered historical references were Han 0.2192 BW and OpenCap 0.2626 BW. These are descriptive cross-cohort comparisons.

Closure measures the frozen kinematic demand minus the sum of the two foot wrenches about the world origin. BWH is body weight times height. Each vector RMS below pools paired frames. The companion JSON gives all six component RMS values and equal-trial means.

| Cohort | Wrenches | Force RMS (N) | Force RMS (BW) | Moment RMS (N·m) | Moment RMS (BWH) |
| --- | --- | --- | --- | --- | --- |
| Walking | J | 10.06 | 0.0156 | 41.52 | 0.0372 |
| Walking | Forceplates | 84.27 | 0.1318 | 126.06 | 0.1177 |
| Running | J | 15.59 | 0.0208 | 41.35 | 0.0359 |
| Running | Forceplates | 188.42 | 0.2776 | 262.98 | 0.2436 |

## M2 · FBLS L5/S1 compression and shear

Both PhysON arms used the same actor-scaled 238-muscle FBLS model, trial IK, score times and frozen boundary hold. The unit of aggregation is the trial. Each compression error is 100 × |J − plate-driven estimate| / max(plate-driven estimate, 0.1 BW) at the specified within-trial percentile. The valid subset requires both arms to pass the frozen IK, SO and reserve gates.

| Cohort | Subset | Trials | 10 Hz ticks | p95 compression APE (%) | Peak compression APE (%) | Shear RMSE (N) | Abs. p95 shear diff. (N) | Abs. peak shear diff. (N) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Walking | All paired | 122 | 404 | 10.58 | 10.90 | 45.80 | 48.73 | 50.13 |
| Walking | Both valid | 121 | 402 | 10.43 | 10.73 | 45.20 | 48.39 | 49.80 |
| Running | All paired | 13 | 36 | 8.30 | 8.12 | 133.45 | 150.25 | 156.73 |
| Running | Both valid | 11 | 32 | 8.61 | 8.40 | 129.79 | 158.28 | 164.06 |

The Han clean-cohort p95 reference was 0.82%. Temporal coverage limits the meaning of a “peak” here. Walking had a median of 3.0 shared 10 Hz ticks per paired trial. Running had a median of 3.0 shared 10 Hz ticks per paired trial. Both compression and shear remain model-derived.

M2 trial dispositions by cohort. Walking paired 122, no common 10Hz frame 4. Running no common 10Hz frame 2, paired 13.

## M1 · Rajagopal static optimization

The frozen 80-muscle PhysON solver used J over its own eligible kinematics. Failure counts come from unique native convergence-failure timestamps mapped to the 50 Hz grid. All attempted frames in this run were also eligible. Synchronized muscle-identified sEMG was unavailable.

| Cohort | Completed / roster | Failed / attempted | Failure (%) | Convergence (%) | Failed / eligible | Eligible failure (%) | Unmatched failure times |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Walking | 126/126 | 13 / 19,369 | 0.07 | 99.93 | 13 / 19,369 | 0.07 | 0 |
| Running | 15/15 | 0 / 861 | 0.00 | 100.00 | 0 / 861 | 0.00 | 0 |
| Combined | 141/141 | 13 / 20,230 | 0.06 | 99.94 | 13 / 20,230 | 0.06 | 0 |

The combined SO and reserve gate passed in 121 of 141 completed trials. Convergence alone cannot validate estimated muscle activity.

## Static geometric check

Signed median marker minus sole height (mm), left / right, by actor. The first three measurements use the model’s neutral global height. The final three use its independently fitted static pose. No offset was applied to the hull. The JSON includes marker heights, counts, areas and hull hashes.

| Actor | Neutral heel | Neutral toe | Neutral 1st meta | Static heel | Static toe | Static 1st meta |
| --- | --- | --- | --- | --- | --- | --- |
| P01 | 104.5 / 112.2 | 109.4 / 108.1 | 100.5 / 103.0 | 17.7 / 28.6 | 22.6 / 24.4 | 13.8 / 19.3 |
| P02 | 61.5 / 62.3 | 64.3 / 65.7 | 60.6 / 64.7 | 17.3 / 19.6 | 20.2 / 22.9 | 16.5 / 22.0 |
| P03 | 11.6 / 15.0 | 13.2 / 13.3 | 8.6 / 5.3 | 18.3 / 18.8 | 20.0 / 17.1 | 15.3 / 9.1 |
| P04 | 128.2 / 135.8 | 131.6 / 129.3 | 125.6 / 130.8 | 17.8 / 45.4 | 21.1 / 38.9 | 15.2 / 40.4 |
| P05 | 116.1 / 115.6 | 116.0 / 113.2 | 116.6 / 113.2 | 30.8 / 29.3 | 30.7 / 27.0 | 31.3 / 26.9 |
| P06 | 97.8 / 95.1 | 89.9 / 87.2 | 82.1 / 82.4 | 42.4 / 41.2 | 34.5 / 33.3 | 26.6 / 28.5 |
| P07 | 103.7 / 102.5 | 97.8 / 97.4 | 91.4 / 95.8 | 40.0 / 40.4 | 34.1 / 35.3 | 27.7 / 33.7 |
| P08 | 123.4 / 125.7 | 120.9 / 119.6 | 116.9 / 114.0 | 26.7 / 36.2 | 24.2 / 30.2 | 20.2 / 24.6 |
| P09 | 0.9 / -1.0 | -1.7 / 0.6 | -0.2 / -8.4 | 33.5 / 19.0 | 30.9 / 20.5 | 32.4 / 11.6 |
| P10 | 54.9 / 55.1 | 55.4 / 55.3 | 47.0 / 50.7 | 25.9 / 28.5 | 26.4 / 28.7 | 18.0 / 24.1 |

## Exposure, provenance and access

The primary study had already decoded and converted these forceplate recordings, and development of the upstream A layer had used the optical corpus. Historical forceplate qualification work also predates the study. The extension locked the hulls and comparison rules before scoring these downstream comparisons. Forceplate inputs were inaccessible to hull, J and M1 workers. The sealed eight-baseline task rows stayed outside the accessible inputs. Exact identity with their shoe assets could not be independently verified.

The solver tag was `v0.1.2-pre-eval-s7-maskfix` (`fc03879432c8b1bc8dfb8e7cc184d82823e62e15`). Preregistration commit `d5e21fd29eca190c751daf9a35390b32d7083832` locked SHA-256 `540d355c141a3a91a8c88d7283e1ce8cd8bcbe7d40ed86def2206d4c081a1eb0`. Ten single-threaded workers shared a 17 GiB cgroup cap per active numerical stage with swap disabled.

The audit recorded **0 forbidden or unresolved opens** across 595 isolated jobs and 595 rehashed syscall traces. Each job retains its host-to-guest mount map. Host orchestration and report rendering fall outside the traced numerical processes. Full access receipt SHA-256 `84fc741dd3311a2ea680a6b982e49c003e92af71be4d592fee41653eb20124bf`. [Access receipt](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261204_external_blind_grouvel_laas/stage1b_modelfoot/access_receipt.json)

The companion ledger includes per-foot and per-actor results, solver gates and the exact excluded-frame counts. [Summary and trial ledger](20261205_external_blind_grouvel_modelfoot_xm.summary.json) · [Frozen manifest](../../config/evalkit_osim_alignment_v1/external_blind_grouvel_modelfoot_prereg_v1.json) · [Numerical artifacts and raw traces](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261204_external_blind_grouvel_laas/stage1b_modelfoot/audit)
