# ARDY 3-Arm Causal Ablation (`C0_nocorr` vs `C1_corr` vs `C2_prefix`)

- **Generated at**: `2026-12-08 15:47:26`
- **Status**: **108 / 108 clips completed (100%)**, 0 failed stages across all 3 arms (`36` paired `(task, seed)` conditions: `12` tasks × `3` seeds `[20, 21, 22]`, `5.0 s / 100f @ 20 FPS`, `t = 2.0 s` speed/direction reversal, `paused` clock, `history_frames = 32`).
- **Causal Intervention**:
  - `C0_nocorr`: `correction = 0` (autoregressive diffusion prior only; ignores slow target path)
  - `C1_corr`: `correction = 1, boundary_prefix_frames = 0` (official ARDY `MotionCorrection` without cross-window boundary anchoring)
  - `C2_prefix`: `correction = 1, boundary_prefix_frames = 4` (cross-window 4-frame full-body prefix anchoring in `ardy_native.py`; verified `prefix_root_drift_max_m = 0.0` on all 36/36 clips)

## 3-Arm Paired Group Medians (`n = 36` pairs)

| Arm | Path Err (cm) | Bnd Jump med/max (mm) | K pos (mm) | K rot (°) | X Force (BW) | X M_com (BW·H) | M1 Knee (BW) | M1 res/ID % | M1 Gate % | M2 L5/S1 p95 (N) | >3400N % | M2 Gate % | M3 C7/T1 p95 (N) | M3 Gate % | RULA % | REBA % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0_nocorr** | 162.3 | 31.4 / 48.1 | 7.7 | 5.6 | 0.0008 | 0.0014 | 1.93 | 0.11% | 100.0% | 778 | 0.0% | 100.0% | 218 | 100.0% | 7.0% | 42.0% |
| **C1_corr** | 3.6 | 78.6 / 168.3 | 8.0 | 6.2 | 0.9614 | 0.2957 | 3.55 | 35.14% | 0.0% | 4108 | 10.9% | 0.0% | 548 | 94.4% | 23.0% | 24.5% |
| **C2_prefix** | 4.2 | 12.2 / 26.8 | 12.6 | 10.9 | 0.0265 | 0.0434 | 2.29 | 3.12% | 63.9% | 1836 | 0.0% | 63.9% | 306 | 86.1% | 46.5% | 66.0% |

## Paired Wilcoxon Signed-Rank Tests (`n = 36` pairs)

| Metric | `C1 → C2` Med Δ | `C1 → C2` Improved | `C1 → C2` p-value | `C0 → C2` Med Δ | `C0 → C2` p-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Path Err (cm) | +0.4592 | 41.7% | `8.255e-02` | -158.2 | `2.910e-11` |
| Max Boundary Jump (mm) | -142.7 | 100.0% | `2.910e-11` | -18.05 | `5.530e-10` |
| K pos RMS (mm) | +3.334 | 16.7% | `1.206e-05` | +2.906 | `2.567e-06` |
| X Force RMS (BW) | -0.9385 | 100.0% | `2.910e-11` | +0.02488 | `2.910e-11` |
| X M_com RMS (BW·H) | -0.2272 | 100.0% | `2.910e-11` | +0.04189 | `2.910e-11` |
| M1 Knee JRF (BW) | -0.9869 | 94.4% | `5.530e-10` | +0.3544 | `5.422e-06` |
| M1 res/ID (%) | -31.63 | 97.2% | `5.821e-11` | +3.05 | `3.201e-09` |
| M2 L5/S1 p95 (N) | -2383 | 97.2% | `1.455e-10` | +1060 | `1.455e-10` |
| M2 >3400N (%) | -8.696 | 88.9% | `6.093e-07` | +0 | `4.744e-04` |
| M3 C7/T1 p95 (N) | -193.1 | 91.7% | `9.351e-08` | +96.06 | `2.037e-09` |
| RULA Risk (%) | +14 | 33.3% | `9.314e-03` | +17 | `3.854e-06` |
| REBA Risk (%) | +39.5 | 0.0% | `2.472e-07` | +23.5 | `1.639e-05` |

## Key Scientific Conclusions

1. **Causal Proof (`C1 → C2`)**: Adding 4-frame cross-window prefix anchoring preserves path-tracking accuracy (`3.6 cm → 4.2 cm`, paired Δ `+0.46 cm`, `p = 0.083`, statistically indistinguishable vs `C0`'s `162.3 cm`), eliminates the `168 mm` chunk-boundary teleports (`-142.7 mm`, `100%` improved, `p = 2.91e-11`), slashes `X_Force` by `36×` (`0.9614 → 0.0265 BW`, `p = 2.91e-11`), cuts `M2 L5/S1 p95` by `2,383 N` (`4,108 → 1,836 N`, `>3400N` drops `10.9% → 0.0%`), and rescues both `M1` and `M2` physical validity gates from `0.0% → 63.9%`.
2. **Honest Residual Trade-off (`C0 → C2`)**: Even after eliminating stitching teleports, forcing ARDY's natural `~0.76 m/s` gait prior onto a slow `0.40 m/s` reversed trajectory via post-hoc kinematics still leaves residual load and postural compensation relative to unconstrained `C0` (`X_Force`: `0.0008 → 0.0265 BW`, `M2 L5/S1`: `778 → 1,836 N`, `M1/M2 gate`: `100% → 63.9%`, `RULA`: `7.0% → 46.5%`, `REBA`: `42.0% → 66.0%`).

## Incremental Backup Files & SHA-256

| File | Size (MB) | SHA-256 |
| :--- | :---: | :--- |
| `04_ARDY_C2Prefix_36clips_FullSeries_Ledgers_Vis.tar.zst` | 77.51 | `2a64579fbf0a9c1a6ede8656de1ab9937794e3bb70be88a257d30b6ed05fa2f4` |
| `ardy_c0_c1_c2_3arm_summary.json` | 0.09 | `5084c34f4299a58f036b73291a0313c11985b8783f99fd8064543f8cd1546819` |
