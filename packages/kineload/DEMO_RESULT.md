# kineload v1 固定 Dev Demo 交付记录

实施工作树：`/home/heinrich/MorionGen-kineload`，分支 `codex/kineload-v1`。
执行代码提交：`72ea5cc94ad08d621a4e3b580466c1cb9b2f1b47`。
A/K/X 锚定 `296365389b0fa5e5810d7042c2ef98381208be4d`，CARBON 锚定
`320c7d42a7bb6333b7b8eac5c3bfaeb5a815fd63`。相对基点仅新增文件。

最终运行：`/home/heinrich/MorionGen-kineload-runs/demo_dev_004`。
固定 actor `han/s001`，动作 `s001_20220513_walk_1`，1,078 帧，69.86 kg。
使用注册的三个标定动作重新执行 Protocol D v2，随后完整执行 K、X/J、X_Tip、M1、M2、M3。
未调整科学参数或更换动作。

## 运行与科学门

| 阶段 | 状态 | 墙钟时间（秒，含隔离启动） | 科学门 |
|---|---|---:|---|
| 标定、模型、K | ok | 128.268 | 1,078 帧均求解成功 |
| X/J、X_Tip | ok | 11.695 | 保存冻结数值指标，见下方评分范围说明 |
| M1 兼容输入 | ok | 5.627 | — |
| M1 | ok | 81.278 | 未过门：DOF10 reserve / ID 比例超限；SO 失败率条件通过 |
| M2 兼容输入 | ok | 4.428 | — |
| M2 | ok | 198.040 | 三项条件均通过 |
| M3 兼容输入 | ok | 4.382 | — |
| M3 | ok | 38.912 | 四项条件均通过 |

总耗时 **477.976644 秒**；完整 cgroup 峰值内存 **413,179,904 bytes**。
请求上限 6,000,000,000 bytes，内核按页取整后的生效值 5,999,996,928 bytes；
swap 使用量与上限均为 0，OOM / OOM kill / memory.max 事件均为 0。
本次 `workers=1`。

M1 的未过门样本保留在 `all_eligible`，`gate_passing` 为空。
三模块适用分母各为 1，过门数依次为 0、1、1。无缺失值填零。
M2 的 pelvis 未建模支撑单独记录，本次 pelvis residual force RMS 为 0.502874701 BW。
M3 的 `x_kernel_ref=null`，实际注入通道为空。

## 可复核产物

- 完整配置：`demo_dev_004/run_config.json`
- 版本化账本：`demo_dev_004/run_ledger.json`
- 自动摘要及阶段回执：`demo_dev_004/summary.md`
- 双口径聚合：`demo_dev_004/aggregate.json`
- 原生访问审计：`demo_dev_004/access_audit.json` 与 `logs/*.trace`
- 交付核验、模型对照、135 项产物哈希：`demo_dev_004/delivery_verification.json`

上述路径均相对于 `/home/heinrich/MorionGen-kineload-runs`。
交付核验重新验证了 197 项已记录输入与代码资产，全部匹配。
8 份 strace 中封存路径系统调用为 0，运行目录外原生写入为 0。
原始数据与冻结工作树没有新增写入；两套冻结工作树的已跟踪文件仍无改动。

| 与冻结 Phase 1 对照的产物 | 本次 SHA-256 | 结果 |
|---|---|---|
| M_K_actor.osim | `75cda30c1a771f38fe0a8e0d1bc97c18dd0c1e3e5bd3904e2d462f43ec858362` | 字节一致 |
| M_X.osim | `d128e824185140695520f7b314f06f8e433753ffb6ba774c0a23947454f36c69` | 字节一致 |
| 全部 1,078 帧 K 数组 | `cc80a722fb600e5c1790209dfad78dc8c17d69ec43b0abb3fd7c30acac999d3d` | 字节一致 |

测试：**62 passed**，覆盖配置、插件、L4、路径与原生隔离、失败传播、聚合及冻结解码器数值对照。
wheel 已构建并可安装，位置为 `dist/kineload-0.1.0-py3-none-any.whl`，SHA-256：
`8920c8ddf73482859696f0a990ddd9b3d1da1f2a5f35dc5170905aa265f4b15e`。

## 结果范围

X_Tip 已计算冻结残差指标及几何诊断；该全动作没有匹配的冻结分窗评分注册，
因此明确记录 `not_classified_without_matching_frozen_score_registration`，不补造分类阈值。
M1 精度仍为 `null` 并记录缺少权威来源；M2/M3 引用已有 CARBON Dev 精度，未用本次 Demo 估计精度。
BVH、SMPL 和 OpenSim MOT 仍是显式未支持的预留格式。

先前的 `demo_dev_001`、`integration_dev_002`、`integration_dev_003` 是保留的调试回执；
正式交付依据为包含重新标定的 `demo_dev_004`。暂停的 Phase 2 现场未恢复。

核验工具为 `examples/verify_demo.py`，每次仅在未存在的目标文件上写入核验及聚合结果；
它不递归展开历史清单中的引用，不修改运行账本。


## ERGO 与跨格式 Dev Demo 追加验收

两组输入均为已授权 h001 Dev 光学观测的现成格式导出，**不是生成模型推理样本**。
A 使用 ARDY rot6，B 使用 MotionLCM pos2；均为 85 帧 / 20 Hz。
Actor 使用同一 Phase 1 han/s001 prebuilt 模型，未重复标定。

ERGO 是纯姿态人因对照层。复用 r3 区间评分表与阈值，缺失颈/腕保持 unknown；
ERGO 的 gate 仅表示有可观测姿态帧，不表示动作可接受，也不依赖肌骨或 X 门。

| 格式 | 模块 | 状态 | 门 | 有效帧覆盖率 / L4 |
|---|---|---|---|---|
| rot6 | m1_lower80_v1 | ok | True | — |
| rot6 | m2_lumbar324_v1 | ok | True | — |
| rot6 | m3_cervical72_v1 | ok | True | — |
| rot6 | ergo_rula_reba_v1 | ok | True | 1.0 |
| pos2 | m1_lower80_v1 | ok | False | — |
| pos2 | m2_lumbar324_v1 | ok | True | — |
| pos2 | m3_cervical72_v1 | not_applicable | False | files_opened=0 |
| pos2 | ergo_rula_reba_v1 | ok | True | 1.0 |

跨格式双口径对照（每组为一个运行记录，n 为可用指标记录数；— 表示无值，未填零）：

| 模块 / 指标 | rot6 all_eligible | rot6 gate_passing | pos2 all_eligible | pos2 gate_passing |
|---|---:|---:|---:|---:|
| m1_lower80_v1 / so_convergence.SO_failure_fraction | 0 (n=1) | 0 (n=1) | 0.0052356 (n=1) | — |
| m1_lower80_v1 / consistency.lower_dof10.reserve_to_ID_ratio | 0.0114106 (n=1) | 0.0114106 (n=1) | 0.0713013 (n=1) | — |
| m1_lower80_v1 / consistency.lower_dof10.reserve_peak_nm | 5.99546 (n=1) | 5.99546 (n=1) | 26.3658 (n=1) | — |
| m1_lower80_v1 / jrf_summary_bw.walker_knee_l.peak_bw | 8.75236 (n=1) | 8.75236 (n=1) | 10.9819 (n=1) | — |
| m1_lower80_v1 / jrf_summary_bw.walker_knee_r.peak_bw | 7.28936 (n=1) | 7.28936 (n=1) | 9.55767 (n=1) | — |
| m1_lower80_v1 / jrf_summary_bw.hip_l.peak_bw | 9.79275 (n=1) | 9.79275 (n=1) | 9.14855 (n=1) | — |
| m1_lower80_v1 / jrf_summary_bw.hip_r.peak_bw | 9.30011 (n=1) | 9.30011 (n=1) | 9.78206 (n=1) | — |
| m2_lumbar324_v1 / ivd_loads.L5_S1.compression_p95_bw | 1.28059 (n=1) | 1.28059 (n=1) | 1.82931 (n=1) | 1.82931 (n=1) |
| m2_lumbar324_v1 / numerical_self_consistency.lower_10dof_reserve_to_id_ratio | 0.108613 (n=1) | 0.108613 (n=1) | 0.139324 (n=1) | 0.139324 (n=1) |
| m2_lumbar324_v1 / numerical_self_consistency.lumbar_3dof_reserve_to_id_ratio | 0.00838109 (n=1) | 0.00838109 (n=1) | 0.00607795 (n=1) | 0.00607795 (n=1) |
| m2_lumbar324_v1 / numerical_self_consistency.pelvis_residual_force_rms_bw | 0.199316 (n=1) | 0.199316 (n=1) | 0.0380114 (n=1) | 0.0380114 (n=1) |
| m2_lumbar324_v1 / numerical_self_consistency.so_failure_fraction | 0 (n=1) | 0 (n=1) | 0 (n=1) | 0 (n=1) |
| m3_cervical72_v1 / cervical_loads.C0_C1.compression_p95_bw | 0.229751 (n=1) | 0.229751 (n=1) | — | — |
| m3_cervical72_v1 / cervical_loads.C7_T1.compression_p95_bw | 0.321298 (n=1) | 0.321298 (n=1) | — | — |
| m3_cervical72_v1 / numerical_self_consistency.neck_6dof_reserve_to_net_id_ratio | 0.000750591 (n=1) | 0.000750591 (n=1) | — | — |
| m3_cervical72_v1 / numerical_self_consistency.so_failure_fraction | 0 (n=1) | 0 (n=1) | — | — |
| ergo_rula_reba_v1 / REBA.class_fractions.certain_acceptable | 0.282353 (n=1) | 0.282353 (n=1) | 0 (n=1) | 0 (n=1) |
| ergo_rula_reba_v1 / REBA.class_fractions.certain_risk | 0.376471 (n=1) | 0.376471 (n=1) | 0.0705882 (n=1) | 0.0705882 (n=1) |
| ergo_rula_reba_v1 / REBA.class_fractions.indeterminate | 0.341176 (n=1) | 0.341176 (n=1) | 0.929412 (n=1) | 0.929412 (n=1) |
| ergo_rula_reba_v1 / REBA.class_fractions.unmeasurable | 0 (n=1) | 0 (n=1) | 0 (n=1) | 0 (n=1) |
| ergo_rula_reba_v1 / REBA.score_interval.lower.max | 6 (n=1) | 6 (n=1) | 4 (n=1) | 4 (n=1) |
| ergo_rula_reba_v1 / REBA.score_interval.lower.mean | 3.16471 (n=1) | 3.16471 (n=1) | 2.23529 (n=1) | 2.23529 (n=1) |
| ergo_rula_reba_v1 / REBA.score_interval.lower.median | 3 (n=1) | 3 (n=1) | 2 (n=1) | 2 (n=1) |
| ergo_rula_reba_v1 / REBA.score_interval.lower.min | 2 (n=1) | 2 (n=1) | 1 (n=1) | 1 (n=1) |
| ergo_rula_reba_v1 / REBA.score_interval.upper.max | 7 (n=1) | 7 (n=1) | 9 (n=1) | 9 (n=1) |
| ergo_rula_reba_v1 / REBA.score_interval.upper.mean | 4.18824 (n=1) | 4.18824 (n=1) | 6.77647 (n=1) | 6.77647 (n=1) |
| ergo_rula_reba_v1 / REBA.score_interval.upper.median | 4 (n=1) | 4 (n=1) | 7 (n=1) | 7 (n=1) |
| ergo_rula_reba_v1 / REBA.score_interval.upper.min | 3 (n=1) | 3 (n=1) | 5 (n=1) | 5 (n=1) |
| ergo_rula_reba_v1 / RULA.class_fractions.certain_acceptable | 0 (n=1) | 0 (n=1) | 0 (n=1) | 0 (n=1) |
| ergo_rula_reba_v1 / RULA.class_fractions.certain_risk | 0.211765 (n=1) | 0.211765 (n=1) | 0 (n=1) | 0 (n=1) |
| ergo_rula_reba_v1 / RULA.class_fractions.indeterminate | 0.788235 (n=1) | 0.788235 (n=1) | 1 (n=1) | 1 (n=1) |
| ergo_rula_reba_v1 / RULA.class_fractions.unmeasurable | 0 (n=1) | 0 (n=1) | 0 (n=1) | 0 (n=1) |
| ergo_rula_reba_v1 / RULA.score_interval.lower.max | 6 (n=1) | 6 (n=1) | 3 (n=1) | 3 (n=1) |
| ergo_rula_reba_v1 / RULA.score_interval.lower.mean | 4.24706 (n=1) | 4.24706 (n=1) | 2.47059 (n=1) | 2.47059 (n=1) |
| ergo_rula_reba_v1 / RULA.score_interval.lower.median | 4 (n=1) | 4 (n=1) | 2 (n=1) | 2 (n=1) |
| ergo_rula_reba_v1 / RULA.score_interval.lower.min | 4 (n=1) | 4 (n=1) | 2 (n=1) | 2 (n=1) |
| ergo_rula_reba_v1 / RULA.score_interval.upper.max | 7 (n=1) | 7 (n=1) | 7 (n=1) | 7 (n=1) |
| ergo_rula_reba_v1 / RULA.score_interval.upper.mean | 7 (n=1) | 7 (n=1) | 7 (n=1) | 7 (n=1) |
| ergo_rula_reba_v1 / RULA.score_interval.upper.median | 7 (n=1) | 7 (n=1) | 7 (n=1) | 7 (n=1) |
| ergo_rula_reba_v1 / RULA.score_interval.upper.min | 7 (n=1) | 7 (n=1) | 7 (n=1) | 7 (n=1) |
| ergo_rula_reba_v1 / observability.left_arm_fraction | 1 (n=1) | 1 (n=1) | 1 (n=1) | 1 (n=1) |
| ergo_rula_reba_v1 / observability.left_wrist_flexion_fraction | 0 (n=1) | 0 (n=1) | 0 (n=1) | 0 (n=1) |
| ergo_rula_reba_v1 / observability.neck_fraction | 1 (n=1) | 1 (n=1) | 0 (n=1) | 0 (n=1) |
| ergo_rula_reba_v1 / observability.right_arm_fraction | 1 (n=1) | 1 (n=1) | 1 (n=1) | 1 (n=1) |
| ergo_rula_reba_v1 / observability.right_wrist_flexion_fraction | 0 (n=1) | 0 (n=1) | 0 (n=1) | 0 (n=1) |
| ergo_rula_reba_v1 / observability.wrist_twist_fraction | 0 (n=1) | 0 (n=1) | 0 (n=1) | 0 (n=1) |
| ergo_rula_reba_v1 / valid_frame_coverage | 1 (n=1) | 1 (n=1) | 1 (n=1) | 1 (n=1) |

| 格式 | 总耗时 / s | 峰值内存 / bytes | swap / OOM | 封存访问 / 越界写入 |
|---|---:|---:|---|---|
| rot6 | 354.351 | 346968064 | 0 / 0 | 0 / 0 |
| pos2 | 305.464 | 327864320 | 0 / 0 | 0 / 0 |

- 92 项 pytest 测试通过；新 wheel 构建与安装验证见交付回执。
- 解码观测与对应注册 D 数组完全一致；所有记录输入、冻结依赖和包装代码哈希复核通过。
- pos2 M3 配置路径故意不可用、基础模型不在白名单；M3 仍返回 not_applicable / files_opened=0。
- 首次 rot6 启动因显式解释器路径丢失 venv 身份而在数值计算前失败；已修复并保留失败目录。

- rot6: [完整账本](/home/heinrich/MorionGen-kineload-runs/demo_dev_006_rot6_retry1/run_ledger.json) · [阶段摘要](/home/heinrich/MorionGen-kineload-runs/demo_dev_006_rot6_retry1/summary.md) · [ERGO 每帧区间](/home/heinrich/MorionGen-kineload-runs/demo_dev_006_rot6_retry1/ergo_rula_reba_v1/frames.json)
- pos2: [完整账本](/home/heinrich/MorionGen-kineload-runs/demo_dev_007_pos2/run_ledger.json) · [阶段摘要](/home/heinrich/MorionGen-kineload-runs/demo_dev_007_pos2/summary.md) · [ERGO 每帧区间](/home/heinrich/MorionGen-kineload-runs/demo_dev_007_pos2/ergo_rula_reba_v1/frames.json)
- [完整双口径指标及单位](/home/heinrich/MorionGen-kineload-runs/format_demo_comparison/aggregate.json) · [哈希、L4 与访问核验](/home/heinrich/MorionGen-kineload-runs/format_demo_comparison/verification.json)


本轮运行代码提交为 `453a372b`。pos2 的 M1 程序正常完成，但 reserve/ID 为 7.13%，超过冻结门的 5%；SO 失败率 0.5236%，其 all_eligible 保留完整数值，gate_passing 为空。M3 的 not_applicable 不计入适用门分母。

两种表示的 ERGO 区间差异包含颈部可观测性差异，不能当作生成模型优劣排名。两组 wrist 均为 unknown，pos2 neck 也为 unknown；源代码、配置和运行回执中均无最低分填补。

修复版 wheel：[kineload-0.1.0-py3-none-any.whl](/home/heinrich/MorionGen-kineload-runs/dist/ergo_v1/kineload-0.1.0-py3-none-any.whl)，SHA-256 为 `f8dd95da74984e3e5b9bedf04aee5ed914fcc574d04d0471581f62ec783389a9`。26 项包内 Python/JSON 资产与本次源码逐字节匹配；[构建、测试及安装核验](/home/heinrich/MorionGen-kineload-runs/dist/ergo_v1/build_verification.json)。两套冻结 worktree 已跟踪文件仍无修改；相对冻结基点 `29636538` 仅新增本包、shim 和测试文件。
