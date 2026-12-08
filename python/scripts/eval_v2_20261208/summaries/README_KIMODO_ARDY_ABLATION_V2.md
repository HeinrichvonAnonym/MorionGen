# KineLoad v2 · Kimodo & ARDY Internal Ablation Backup (`20261207_kimodo_ardy_ablation_v2`)

- **Generated at**: `2026-12-08 14:39:56`
- **Status**: **272 / 272 clips completed (100%)**, 0 crashes (`271/272` all stages `ok`; `kimodo_p056_postprocess` legitimately returned contract status `insufficient_observation` on M2).
- **Design**:
  - **Kimodo** (`128` clips = `64` pairs `raw` vs `postprocess`, unbiased stratified sample `seed=20261207` across all 16 strata of `kimodo-stratified-20261008`, `rot6`, `30 FPS`, mean `3.47 s`)
  - **ARDY 5s `paused`** (`72` clips = `36` pairs `C0_nocorr` vs `C1_corr`, `12` tasks × `3` seeds `20/21/22`, `5.0 s / 100f @ 20 FPS`, switch at `t=2.0 s`, `history_frames=32`)
  - **ARDY 5s `realtime`** (`72` clips = `36` pairs `C0_nocorr` vs `C1_corr`, exclusive dual RTX A4000 run with verified `exact_prompt_cache_v2`; replan med `143.5 ms` C0 / `160.6 ms` C1 < `400 ms` budget)

## Group Medians (All 272 Clips, Unfiltered)

| Group | N | K pos (mm) | K rot (°) | X Force (BW) | X M_com (BW·H) | M1 Knee (BW) | M1 Gate % | M2 L5/S1 p95 (N) | >3400N % | M2 Gate % | M3 C7/T1 p95 (N) | M3 Gate % | RULA % | REBA % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **kimodo_raw** | 64 | 15.1 | 11.1 | 0.0080 | 0.0124 | 1.98 | 68.8% | 1606 | 0.0% | 76.6% | 264 | 85.9% | 54.4% | 68.1% |
| **kimodo_postprocess** | 64 | 15.1 | 11.3 | 0.0113 | 0.0142 | 2.03 | 66.7% | 1520 | 0.0% | 76.2% | 259 | 84.4% | 50.6% | 71.1% |
| **ardy_paused_C0** | 36 | 7.7 | 5.6 | 0.0008 | 0.0014 | 1.93 | 100.0% | 778 | 0.0% | 100.0% | 218 | 100.0% | 7.0% | 42.0% |
| **ardy_paused_C1** | 36 | 8.0 | 6.2 | 0.9614 | 0.2957 | 3.55 | 0.0% | 4108 | 10.9% | 0.0% | 548 | 94.4% | 23.0% | 24.5% |
| **ardy_realtime_C0** | 36 | 7.7 | 5.6 | 0.0008 | 0.0014 | 1.93 | 100.0% | 778 | 0.0% | 100.0% | 218 | 100.0% | 7.0% | 42.0% |
| **ardy_realtime_C1** | 36 | 8.0 | 6.2 | 0.9614 | 0.2957 | 3.55 | 0.0% | 4108 | 10.9% | 0.0% | 548 | 94.4% | 23.0% | 24.5% |

## Paired Wilcoxon Signed-Rank Highlights

- **ARDY `C0 → C1` (`n=36` pairs, both `paused` and `realtime`)**: 36/36 (100%) worsened on `X_Force` (`+0.961 BW`), `X_Mcom` (`+0.294 BW·H`), `M1 Knee` (`+1.60 BW`, gate `100% → 0%`), `M2 L5/S1` (`+3257 N`, gate `100% → 0%`), and `M3 C7/T1` (`+326.5 N`), all **`p = 2.91e-11`**, while `K pos` was statistically unchanged (`-0.41 mm`, `p = 0.252`).
- **Kimodo `raw → postprocess` (`n=64` pairs)**: statistically neutral across all biomechanical layers (`p > 0.23` on K, X, M1, M2, M3).
- **ARDY `paused → realtime` (`n=36` pairs × C0/C1, warm prompt cache)**: zero degradation (`delta = 0`, `p = 1.0`) because native replan (`143.5 / 160.6 ms`) stayed strictly below the `400 ms` commit window.

## Backup Archives & SHA-256 Checksums

| File | Size (MB) | SHA-256 |
| :--- | :---: | :--- |
| `01_KimodoARDY_Reports_Ledgers_Manifests_Vis.tar.zst` | 19.02 | `1179825abb4f47f548a32343d9712b64aad28c66dba9a839fd61e9e85ddca337` |
| `02_KimodoARDY_Setup_FrozenActors_Rigs.tar.zst` | 0.16 | `ba0670334713ec23255a5760839936180d031611506798a1f744fe5c8f49f525` |
| `03_KimodoARDY_FullSeries_272clips_NPZ.tar.zst` | 432.16 | `15ef4aa3bc1f0781c180c7b463274a4094e178ab01320800ad4a0918fc267792` |
