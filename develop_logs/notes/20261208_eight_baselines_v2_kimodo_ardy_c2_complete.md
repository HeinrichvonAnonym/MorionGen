# 2026-12-08 · 8 基线 KineLoad v2 全量评测、Kimodo/ARDY 内部消融与 ARDY C2_prefix 因果闭环总记录

- **日期**: `2026-12-06 ~ 2026-12-08`
- **基准代码基线**: `codex/benchmark-8baselines-eval-v1` (`0a8b1e66`)，归档分支 `archive/eval-v2-8baselines-20261208`
- **评测总规模**: **1,148 条完整 KineLoad v2（`K → X → M1 → M2 → M3 → ERGO`）评测片段 + 36 条 ARDY realtime `C2_prefix` 延迟与轨迹等价校验**

## 1. 六基线 KineLoad v2 全量归档（840 / 840，0 失败）
- 目录: `/media/...8391/MorionGen/eval_runs/20261206_six_methods_v2/`
- 覆盖: `CLoSD` (56), `DART` (56), `CHOIS` (24), `MotionLCM` (160), `PRIMAL` (224), `OmniControl` (320)
- 无偏可视化抽样 (`seed=20261207`): `closd_0010`, `dart_0051`, `chois_0004`, `motionlcm_0038`, `primal_0037`, `omnicontrol_0085`
- Google Drive 归档: `Six_Methods_v2_20261207` (`ID: 1kJaq_mNLq8Tdd4XmDepmKWPmPnwvmOCm`, 5 files, `4.47 GB`)

## 2. Kimodo & ARDY 内部消融（272 + 36 = 308 条全链路 v2 + 36 条 realtime C2 校验）
- **环境与数据准备**:
  - 修复 `outputs/assets/text/llm2vec/original_base/` 8 条旧挂载路径软链（`...839 → ...8391`）。
  - 冻结 `Protocol D v2` 中性模型：`kimodo` (`SOMASkeleton77`, `1.697 m`)、`ardy` (`CoreSkeleton27`, `1.774 m`)。
  - **Kimodo** (`128` 条 = `64` 对 `raw vs postprocess`, `seed=20261207` 跨 16 分层抽样, `30 FPS`, 均值 `3.47 s`): 后处理在 K/X/M1/M2/M3 各层均统计中性（`p > 0.23`；`raw` 与 `postprocess` M1/M2 通过率 `68.8%/76.6%` vs `66.7%/76.2%`）。
  - **ARDY 5s `paused` vs `realtime` (`C0_nocorr` vs `C1_corr`, 12 tasks × 3 seeds [20, 21, 22], `t=2.0s` 折返)**:
    - 双 RTX A4000 实测 warm prompt cache 下 `realtime` replan 中位延迟 `143.5 ms` (`C0`) / `160.6 ms` (`C1`) `< 400 ms` 预算，`paused → realtime` 退化为 `0.0` (`p = 1.0`)。
    - `C0 → C1` (`n=36` 对) 暴露官方 `MotionCorrection` 缺失跨窗边界锚定导致每 8 帧 (`0.40s`) 出现中位 `157.9 mm`（最大 `350.5 mm`）瞬移：`X_Force` 从 `0.0008 → 0.9614 BW`，`L5/S1 p95` 从 `778 → 4,108 N`，`M1/M2` 门控双双从 `100.0% → 0.0%` (`p = 2.91e-11`)。

## 3. ARDY 因果修复第三臂 `C2_prefix`（`boundary_prefix_frames=4`）
- **Paused 3-Arm 完整闭环 (`n = 36` 对, `108/108` 全阶段 `ok`, `prefix_root_drift_max_m = 0.0`)**:
  - **因果证成 (`C1 → C2`)**: 路径误差统计无差异（`3.6 → 4.2 cm, p = 0.083`），最大窗界跳变从 `168.3 → 26.8 mm`（`-142.7 mm, 100%` 改善, `p = 2.91e-11`），`X_Force` 降 **36×**（`0.9614 → 0.0265 BW`），`M1 res/ID` 降 **11×**（`35.14% → 3.12%`），`M2 L5/S1 p95` 降 **2,383 N**（`4,108 → 1,836 N`，`>3400N` 从 `10.9% → 0.0%`），`M1/M2` 门控双双从 **`0.0% → 63.9%`**。
  - **诚实的残余权衡 (`C0 → C2`)**: 事后运动学强行压制自然 `~0.76 m/s` 步态至 `0.40 m/s` 慢速折返仍有前倾/制动代偿（`K pos`: `7.7 → 12.6 mm`，`M1/M2` 门控 `63.9%` vs `100%`，`RULA/REBA`: `7%/42% → 46.5%/66.0%`）。
- **Realtime `C2_prefix` 实时延迟与轨迹等价校验（36 条 / 468 次 replan）**:
  - Replan 延迟中位 **`141.9 ms`**，p95 **`157.56 ms`**（远低于 `400 ms` 实时提交窗；仅 2 次首帧冷启动超 400ms）。
  - 与 `paused C2_prefix` 逐帧比对：`max_joint_diff = 0.000000 mm`，`max_rot_diff = 0.000000`（**100% 比特级完全一致**），证明跨窗 4 帧锚定满足实时约束且零实时退化。

## 4. 全库 8 方法 1,148 条异常指纹排查
- **固定周期窗界瞬移**: 仅 `ARDY C1_corr` 独有（`100%`, 严格 8 帧周期）。
- **单帧空间约束硬拽**: `OmniControl` 在 `t=2.5s`（第 50/51 帧）最显著；拆解其既有 `2×2` 内部消融可见 `realism=0, spatial=0` 为 `0%` 瞬移（`M1 91.2% / M2 87.5%`），`realism=0, spatial=1` 暴涨至 `20.0%` 瞬移（`M1 31.2% / M2 2.5%`），打开 `realism=1` 后回落至 `5.0%`（`X_F` 降 `3.5×`）。
- **其余失效机制**: `Kimodo` 强约束分层（`~24% X_F ≥ 0.05`）、`CLoSD` 目标切换时连续 3–5 帧高频急刹连爆（`M1 0% / M2 39.3%`）、`DART` 无瞬移但持续滑步与下肢失配（`M1 8.9% / M2 94.6%`）、`PRIMAL` 极稳（`M1 99.6%`）仅关闭 `inertialize` 消融臂出现单条脉冲。
