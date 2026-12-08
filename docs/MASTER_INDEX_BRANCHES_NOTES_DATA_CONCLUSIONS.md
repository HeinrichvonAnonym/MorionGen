# MorionGen 项目总清单：全部分支、开发笔记、实验数据与核心结论汇总

- **汇总时间**: `2026-12-08 18:27`
- **主 Git 仓库**: `/home/heinrich/MorionGen`（Remote: `https://github.com/HeinrichvonAnonym/MorionGen.git`）
- **评测数据根目录（HDD）**: `/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/eval_runs/`
- **在线交互可视化看板**: http://127.0.0.1:8765/vis（6 基线无偏抽样 + Kimodo 配对 + ARDY 三臂同屏对比）

---

## 一、全部 Git 分支、Worktree 与离线归档清单（14 个分支 + 3 个 Tag）

| 分支名 | 最新 Commit | 日期 | 相对 `master` | 远端状态 | 核心定位与内容 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `archive/eval-v2-8baselines-20261208` | `ded5ace3` | `2026-12-08` | `+23/-0` | 本地新建（已打包至云端 `.bundle`） | **【最新总归档】** 8 基线 v2 全量 (`1,148` 条) + Kimodo/ARDY `C2_prefix` 因果闭环脚本/汇总 + 笔记目录 + 总清单 |
| `codex/benchmark-8baselines-eval-v1` | `0a8b1e66` | `2026-12-06` | `+22/-0` | 本地（已打包至云端 `.bundle`） | 8 基线 KineLoad v2 评测主力代码分支（含 bwrap SIGKILL 修复与断点续跑） |
| `codex/external-blind-grouvel-laas-v1` | `c49ab225` | `2026-12-05` | `+11/-0` | `origin/codex/external-blind-grouvel-laas-v1` | Grouvel LAAS (2024) 外部盲测与 Type-2 力台/腰椎迁移勘误 |
| `archive/akxm-kineload-v1-20261204` | `f6826e89` | `2026-12-04` | `+3/-0` | `origin/archive/akxm-kineload-v1-20261204` | 冻结版 KineLoad v0.1.0 软件包与相位解缠绕验证归档快照 |
| `codex/k2-0-handoff` | `b60856ec` | `2026-12-03` | `+217/-1` | 本地（已打包至 HDD 全量 `.bundle`） | K2.0 交接与 M2 (FBLS) 外力 J 对齐至 Protocol D v2 |
| `codex/kineload-v1` | `b05899fd` | `2026-12-03` | `+227/-1` | 本地（已打包至 HDD 全量 `.bundle`） | KineLoad v0.1.0 核心打包、无损解缠绕验证与 wheel 构建 |
| `codex/protocol-d-v2` | `cb098c11` | `2026-12-03` | `+219/-1` | 本地（已打包至 HDD 全量 `.bundle`） | Protocol D v2 骨骼标定与 Phase 2 回归验证 |
| `codex/k5-actor-prior` | `a5364669` | `2026-11-28` | `+181/-1` | 本地（已打包至 HDD 全量 `.bundle`） | K5 角色先验与 Grand Challenge 下肢认证 |
| `master` | `ab180b10` | `2026-11-23` | `+0/-0` | `origin/master` | 主干基线（`kx align version5`） |
| `codex/k4-han-kx-smoke` | `9139f4b7` | `2026-11-22` | `+1/-1` | 本地（已打包至 HDD 全量 `.bundle`） | Han KX-dev 冻结 K4 对齐试点 |
| `codex/k4-gpu-engineering-20261119` | `64945033` | `2026-11-19` | `+35/-28` | 本地（已打包至 HDD 全量 `.bundle`） | K4 GPU 加速工程化与精确 CPU 状态重放验证 |
| `codex/k4-torch-20261119` | `f72833a8` | `2026-11-19` | `+13/-28` | 本地（已打包至 HDD 全量 `.bundle`） | K4 PyTorch GPU vs CPU 端到端精度对比 |
| `codex/k4-budget-v3` | `dfe82393` | `2026-11-18` | `+1/-61` | 本地（已打包至 HDD 全量 `.bundle`） | K4 闭合预算 v3 与输入裕量冻结选择 |
| `codex/k4-rate-targets` | `71a4e7f9` | `2026-11-18` | `+1/-127` | 本地（已打包至 HDD 全量 `.bundle`） | K4 方向变化率目标约束实验 |

- **Tags**: `freeze-20261109` (`a2f62ac9`), `v0.1.1-pre-eval-nanfix` (`f1503ecb`), `v0.1.2-pre-eval-s7-maskfix` (`54f3ac6a`)。
- **活跃本地 Worktrees**: `/home/heinrich/MorionGen`（主仓）、`/home/heinrich/MorionGen-eval-v1`（`codex/benchmark-8baselines-eval-v1`）、`MorionGen-k2-handoff`、`MorionGen-k4-han-kx-smoke`、`MorionGen-k5-actor-prior`、`MorionGen-kineload`、`MorionGen-protocold-v2`。
- **双份 Git 离线 Bundle 归档**（均通过 `git bundle verify`）：
  - **云端核心包**：`MorionGen_EvalV2_MainBranches_20261208.bundle`（`222.1 MB`，Drive ID `1FgjdM0pTAIAGH90ZWwu7UlWT1r386VSm`），含 `master`、`archive/akxm-kineload-v1-20261204`、`codex/external-blind-grouvel-laas-v1`、`codex/benchmark-8baselines-eval-v1`、`archive/eval-v2-8baselines-20261208` 与全部 3 个 tag，单条命令 `git clone MorionGen_EvalV2_MainBranches_20261208.bundle` 即可完整还原。
  - **本地 HDD 全 14 分支包**：[MorionGen_14Branches_20261208.bundle](file:///media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/eval_runs/20261208_final_archive/MorionGen_14Branches_20261208.bundle)（`2.7 GB`，保留全部 14 个实验分支完整对象）。
- **一键同步至 GitHub 远端**（因当前环境未配置 GitHub 凭据，在终端输入一次凭据即可推送两条最新分支）：
  ```bash
  git -C /home/heinrich/MorionGen push origin codex/benchmark-8baselines-eval-v1 archive/eval-v2-8baselines-20261208
  ```

---

## 二、全部开发笔记汇总（去重共 `330` 份）

已合并全部 13 个 Git 分支追踪笔记（254 份）+ 本地未追踪早期笔记（68 份）+ 2026-12-07/08 最新报告与总记录（8 份），去重打包为 **`MorionGen_All_DevNotes_20261208.tar.zst`**（`1.0 MB`，Drive ID `1At5xxvzH9IQnpp89yx24KXVrShs9IGxf`），逐文件索引见 [DEV_NOTES_CATALOG.md](file:///media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/eval_runs/20261208_final_archive/DEV_NOTES_CATALOG.md)（Drive ID `12-KMbldZAVjVJ57zsDmaRO-F8RAE1Nfm`）。

| 研发阶段 | 时间跨度 | 涵盖的核心工作与代表笔记 |
| :--- | :---: | :--- |
| **Phase 1 · 基线部署与原生评测** | `2026-10` | 8 大动作生成基线环境部署、Prompt/权重审计、KIT-ML / HumanML3D / BABEL 数据盘点 |
| **Phase 2A · 评测框架原型与复盘** | `2026-11-01~15` | `M0 / M1 / E / X3` 早期原型、E 系列失败复盘、EvalKit Dev/Heldout 诊断、ERGO 工效学参考验证 |
| **Phase 2B · K/X/A 对齐与多库验证** | `2026-11-16~30` | K4/K5 Actor Prior、S6/S7/S8 投影与断层处理、OpenCap / Han / OrthoLoad / Grand Challenge 盲测认证 |
| **Phase 3 · KineLoad 冻结与外部盲测** | `2026-12-01~05` | `X_tip` 倾覆注入与噪声底、`M1(80肌)+M2(238肌)+M3(72肌)` 全链验证、Protocol D v2 复核、Grouvel LAAS (2024) 外部盲测与勘误 |
| **Phase 4 · 八基线 v2 全量与 ARDY 因果闭环** | `2026-12-06~08` | 6 基线 v2 840 条验收、Kimodo 128 条 raw/postprocess、ARDY 180+36 条 paused/realtime `C0/C1/C2_prefix`、1,148 条异常总排查（详见 [20261208_eight_baselines_v2_kimodo_ardy_c2_complete.md](file:///media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/eval_runs/20261208_final_archive/20261208_eight_baselines_v2_kimodo_ardy_c2_complete.md)） |

---

## 三、全部实验数据与 Google Drive 云端归档总表（5 大目录）

| 云端目录 | Folder ID | 核心文件与压缩包（已全量校验） | 总大小 | 数据覆盖范围 |
| :--- | :--- | :--- | :---: | :--- |
| **`MorionGen_AKXM_v20261204`** | `1B8dT4uum29nsfwZTzaRnODY0rmzG4h2j` | `01_Reports_Charts_KineLoad` (`25.8M`)、`02_A_ProtocolD_v2` (`106.3M`)、`03_K_Alignment` (`7.2G`)、`04a/04b_X` (`18.3G`)、`05_M_476Muscles` (`256M`)、PPT (`23M`) | ~25.9 GB | KineLoad v0.1 标定、OpenCap / Han / OrthoLoad / Grand Challenge 全链基准 |
| **`External_Blind_Grouvel_LAAS_v20261205`** | `1rr4IufGgY6axamnUBn1cjosKREVUz2D6` | `01_Grouvel_Reports_Vis` (`1.8M`)、`02_Grouvel_Audited_Outputs` (`1.7G`)、2 份盲测与勘误报告 | ~1.7 GB | Grouvel LAAS (2024) 外部独立盲测（Type-2 力台与腰椎迁移） |
| **`Six_Methods_v2_20261207`** | `1kJaq_mNLq8Tdd4XmDepmKWPmPnwvmOCm` | `01_Reports_Ledgers` (`34M`)、`02_Setup_Actors` (`212.1M`)、`03_FullSeries_840clips_NPZ` (`4.1G`)、`six_methods_v2_840clips_summary.json` | ~4.47 GB | 6 基线 v2 全量 **840 / 840**（CLoSD 56 / DART 56 / CHOIS 24 / MotionLCM 160 / PRIMAL 224 / OmniControl 320） |
| **`Kimodo_ARDY_Ablation_v2_20261208`** | `1MfE1FCKfEuoDSTW_ao4z3te9QgpiS5o7` | `01/02/03`（272 条, `451.4M`）、`04_ARDY_C2Prefix_36clips` (`77.5M`, `1oIW4odb1YruuuFAQS03dx1SaOUeZc_CF`)、**`05_ARDY_Realtime_C2Prefix`** (`7.3M`, `1axHEK94MNgJK6wfW9BUoa-meLI-WXImv`)、`ardy_realtime_c2_prefix_verification.json` (`1b7cp1oagjPqQe8AA28YguxaHCHGn6j7p`)、3 份汇总 JSON/README | ~536 MB | Kimodo 128 条（64 对 raw/post）+ ARDY 180 条全链 v2（paused/realtime `C0/C1` + paused `C2_prefix`）+ 36 条 realtime `C2_prefix` 延迟与等价验证 |
| **`MorionGen_Archive_Notes_Git_Index_20261208`** | `1dKXF6xfk5e4ZkfELfSSCnFGLbVaWGJGD` | `MorionGen_All_DevNotes_20261208.tar.zst` (`1At5xxvzH9IQnpp89yx24KXVrShs9IGxf`)、`DEV_NOTES_CATALOG.md` (`12-KMbldZAVjVJ57zsDmaRO-F8RAE1Nfm`)、`20261208_eight_baselines_v2_kimodo_ardy_c2_complete.md` (`1HHt82AIhLtESstMu44qG2RXDl8jLK6wy`)、`cross_8methods_1148clips_anomaly_audit.json` (`1GdCc17yYVqopt4WEDaZDOi2uhjKAE2H5`)、`MorionGen_EvalV2_MainBranches_20261208.bundle` (`222.1M`, `1FgjdM0pTAIAGH90ZWwu7UlWT1r386VSm`)、`MASTER_INDEX_BRANCHES_NOTES_DATA_CONCLUSIONS.md` (`1uXUcEwSg2kqp8Egby8XuaCVm5h9qJhjb`) | ~223 MB | 全历史 330 份笔记 + 5 大核心分支离线 Git 归档 + 跨 8 方法 1,148 条异常总审计 + 本总清单 |

---

## 四、全库核心实验结论汇总（8 大基线 · 1,148 条 KineLoad v2 + 36 条 Realtime C2 校验）

### 4.1 8 方法全链路横向对比表（中位数与物理有效性门控）

| 方法 / 组别 | N | K pos (mm) | X Force (BW) | M1 Gate | M2 Gate | M3 Gate | M2 L5/S1 p95 (N) | MaxStep (mm) | >50mm 瞬移占比 | Max 角速 (°/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `primal` | 224 | 14.9 | 0.0003 | **99.6%** | 91.5% | 100.0% | 766 | 3.8 | 1.8% | 50 |
| `motionlcm` | 160 | 18.5 | 0.0001 | **92.5%** | **91.9%** | 0.0%* | 874 | 6.1 | 1.9% | 277 |
| `kimodo:raw` | 64 | 15.1 | 0.0080 | 68.8% | 76.6% | 85.9% | 1,606 | 31.1 | 10.9% | 401 |
| `kimodo:postprocess` | 64 | 15.1 | 0.0113 | 65.6% | 75.0% | 84.4% | 1,520 | 29.5 | 10.9% | 388 |
| `omnicontrol` (全部 2×2) | 320 | 32.9 | 0.0082 | 58.4% | 44.7% | 0.0%* | 1,449 | 15.2 | 7.2% | **733** |
| `dart` | 56 | 28.9 | 0.0561 | 8.9% | 94.6% | 51.8% | 1,753 | 50.9 | 0.0% | 378 |
| `closd` | 56 | 20.9 | 0.0265 | 0.0% | 39.3% | 60.7% | 1,440 | 54.5 | 71.4% | 449 |
| `chois` (含物体外力) | 24 | 21.2 | — | — | — | 87.5% | — | 49.1 | 8.3% | 408 |
| `ardy_paused:C0_nocorr` | 36 | 7.7 | 0.0008 | **100.0%** | **100.0%** | 100.0% | 778 | 47.8 | 0.0% | 295 |
| `ardy_paused:C1_corr` | 36 | 8.0 | **0.9614** | **0.0%** | **0.0%** | 94.4% | **4,108** | **157.9** | **100.0%** | 177 |
| `ardy_paused:C2_prefix` | 36 | 12.6 | **0.0265** | **63.9%** | **63.9%** | 86.1% | **1,836** | **40.3** | **0.0%** | 290 |
| `ardy_realtime:C0 / C1` | 72 | 7.7 / 8.0 | 0.0008 / 0.9614 | 100% / 0% | 100% / 0% | 100% / 94.4% | 778 / 4,108 | 47.8 / 157.9 | 0% / 100% | 295 / 177 |

> *注：`motionlcm` 与 `omnicontrol` 为纯位置模态（`pos3`，无头部旋转观测），故 `M3` 颈椎门控按契约标为不可观测；`chois` 为含物体搬运外力场景，无外力地面反作用力假设不适用（契约返回 `unsupported_load_type`）。

### 4.2 五大核心科学结论

1. **ARDY 三臂因果闭环（`C0_nocorr` vs `C1_corr` vs `C2_prefix`，`n = 36` 对）**：
   - **官方 `C1_corr` 力学崩塌根因**：官方 `MotionCorrection` 缺失跨窗边界锚定，每 `8` 帧（`0.40 s`）产生中位 `157.9 mm`（最高 `350.5 mm`）瞬移，使 `X_Force` 暴涨 **1,200×**（`0.0008 → 0.9614 BW`）、腰椎 `L5/S1 p95` 飙至 `4,108 N`（超 NIOSH `3400 N` 限值 `10.9%`），`M1 / M2` 门控双双从 `100.0%` 崩塌至 **`0.0%`**（`p = 2.91e-11`）。
   - **跨窗 4 帧锚定修复（`C1 → C2_prefix`）**：在路径误差统计无差异（`3.6 → 4.2 cm, p = 0.083`）的前提下，最大窗界跳变骤降 `-142.7 mm`（`100%` 改善，`p = 2.91e-11`），`X_Force` 降 **36×**（`0.9614 → 0.0265 BW`），`M1 res/ID` 降 **11×**（`35.14% → 3.12%`），`M2 L5/S1 p95` 降 **2,383 N**（`4,108 → 1,836 N`，`>3400N` 清零至 `0.0%`），`M1 / M2` 门控双双由 **`0.0%` 救回 `63.9%`**。
   - **实时性闭环验证（`realtime C2_prefix`，36 条 / 468 次 replan）**：打开跨窗 4 帧锚定后，replan 中位延迟仅 **`141.9 ms`**（p95 **`157.6 ms`**，远低于 `400 ms` 提交窗；`C0 = 143.5 ms, C1 = 160.6 ms`），且全部 36 条轨迹与 `paused C2_prefix` 逐帧位置/旋转最大误差均为 **`0.000000`**（比特级等价，零实时退化）。
   - **残余物理权衡（`C0 → C2_prefix`）**：消除拼接瞬移后，用事后运动学强行压制自然 `~0.76 m/s` 步态至 `0.40 m/s` 慢速折返仍有持续前倾/制动代偿（`M1/M2` 门控 `63.9%` vs `100%`，`RULA/REBA` 风险 `7.0%/42.0% → 46.5%/66.0%`）。
2. **OmniControl `2×2` 内部因果消融（`realism × spatial`，320 条）**：
   - `realism=0, spatial=0`：`0.0%` 瞬移、`X_F = 0.0000 BW`、`M1 91.2% / M2 87.5%`；
   - `realism=0, spatial=1`（`t=2.5s` 第 50 帧硬拉空间约束）：`>50mm` 瞬移暴涨至 **`20.0%`**（集中在第 50/51 帧，最高 `128.2 mm`）、`X_F = 0.0469 BW`、`M1 31.2% / M2 2.5%`；
   - `realism=1, spatial=1`（开启 Realism 引导）：瞬移回落至 **`5.0%`**、`X_F` 降 **3.5×**（`0.0133 BW`）、`M1/M2` 回升至 `43.8% / 11.2%`。
3. **Kimodo `raw vs postprocess`（`n = 64` 对）**：
   - 后处理在 K / X / M1 / M2 / M3 各层均统计中性（`p > 0.23`）；强约束分层（`fullbody / end-effectors`）有 `~24%` 出现 `X_F ≥ 0.05 BW`，且后处理无法修复强约束冲突。
4. **全库 8 方法物理失效谱系**：
   - **固定周期窗界瞬移**：仅 `ARDY C1_corr` 独有（每 8 帧，`100%`）；
   - **单帧空间约束硬拽 + 极高频抖动**：`OmniControl`（第 50/51 帧，`MaxW = 733°/s`）与 `Kimodo` 强约束子集；
   - **非瞬移类动力学失配**：`CLoSD`（RL 目标切换时连续 3–5 帧高加速连爆，`M1 0% / M2 39.3%`）与 `DART`（无瞬移但持续滑步与下肢动力学偏差，`M1 8.9%` 而 `M2 94.6%`）；
   - **最稳方法**：`PRIMAL`（`M1 99.6% / M2 91.5%`，唯一高残余脉冲来自刻意关闭平滑的 `inertialize=0` 消融臂）与 `MotionLCM`（`M1 92.5% / M2 91.9%`）。
5. **数据有效性核验**：全库 1,148 条已有 KineLoad v2 评测与 36 条 `ARDY realtime C2_prefix` 校验结果**全部有效，0 条需推倒重跑**。
