# KineLoad v2 · Six-Baseline Full Evaluation Backup (`20261206_six_methods_v2`)

- **Generated at**: `2026-12-07 20:42:36`
- **Status**: **840 / 840 clips completed (100%)**, 0 missing ledgers, 0 failed stages; all 4 batch completion receipts signed (`manifest=91eb8351ca2368e26971721f7a48c61c22bdf44bff83d9ee560e5459ff3bcbd2`).
- **Local full raw archive (51 GiB incl. strace & OpenSim XML/STO)**: `/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/eval_runs/20261206_six_methods_v2`

## Headline 6-Baseline Medians (All 840 Completed Clips, Unfiltered)

| Method | N | K pos (mm) | K rot (deg) | X Force (BW) | X M_com (BW·H) | M1 Knee (BW) | M1 Gate % | M2 L5/S1 p95 (N) | M2 Gate % | M3 C7/T1 p95 (N) | M3 Gate % | RULA Risk % | REBA Risk % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **closd** | 56 | 20.9 | 9.4 | 0.0265 | 0.0150 | 2.80 | 0.0% | 1440 | 39.3% | 485 | 60.7% | 3.3% | 1.8% |
| **dart** | 56 | 28.9 | 11.6 | 0.0561 | 0.0538 | 2.97 | 8.9% | 1753 | 94.6% | 675 | 51.8% | 9.2% | 15.0% |
| **chois** | 24 | 21.2 | 18.0 | N/A | N/A | N/A | N/A | N/A | N/A | 325 | 87.5% | 46.2% | 65.8% |
| **motionlcm** | 160 | 18.5 | N/A | 0.0001 | 0.0001 | 1.66 | 92.5% | 874 | 91.9% | N/A | N/A | 0.0% | 16.0% |
| **primal** | 224 | 14.9 | 15.1 | 0.0003 | 0.0006 | 1.01 | 99.6% | 765 | 91.5% | 170 | 100.0% | 0.0% | 4.3% |
| **omnicontrol** | 320 | 32.9 | N/A | 0.0082 | 0.0099 | 1.73 | 58.4% | 1449 | 44.7% | N/A | N/A | 0.0% | 9.7% |

## Backup Archives & SHA-256 Checksums

| File | Size (MB) | SHA-256 | Contents |
| :--- | :---: | :--- | :--- |
| `01_SixMethodsV2_Reports_Ledgers_Checkpoints_Vis.tar.zst` | 34.00 | `8911bcbafd4df27717544cb15a3c528f2738ab2be179ad3190d2fa196a8d855d` | 840-clip summary JSON, all 840 run_ledger/run_config/summary/access_audit, checkpoints, batch receipts, signed manifest+pin, and unbiased 6-baseline GIF/3M visual audit |
| `02_SixMethodsV2_Setup_FrozenActors_Rigs.tar.zst` | 212.06 | `d1da7e4f2973df12c4414384733891b8e9cf3d46903a282fec4314918774906a` | Frozen source-rest-rig-3 input_rig.json & Protocol D v2 actors (M_K_actor.osim, M_X.osim, mapping.json, shoe.json) for all 6 baselines |
| `03_SixMethodsV2_FullSeries_840clips_NPZ.tar.zst` | 4226.20 | `12e10256651d4ee6a2f37024ed3c44183441e33636102e14f1d3d3693e584b52` | Complete K/X/M1/M2/M3/ERGO .npz time-series arrays across all 840 clips (reproduces all plots, animations, and biomechanical distributions) |
