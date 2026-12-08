# MorionGen 全部开发笔记总目录 (`DEV_NOTES_CATALOG.md`)

- **汇总时间**: `2026-12-08 16:16:09`
- **去重后笔记总数**: **`330` 份 Markdown 文档**（合并全部 13 个 Git 分支追踪笔记 + 本地未追踪历史笔记 + 2026-12-07/08 最新实验报告）
- **归档压缩包**: `MorionGen_All_DevNotes_20261208.tar.zst`

## 按研发阶段统计

| 研发阶段 | 笔记数 |
| :--- | :---: |
| Phase 1 · 2026-10 基线搭建、数据下载与原生评测准备 | 10 |
| Phase 2A · 2026-11 上旬 评测框架原型（M0/M1/E/X3/EvalKit Dev） | 31 |
| Phase 2B · 2026-11 下旬 K/X 对齐、Actor Prior、Protocol D 与 OpenCap/Han/OrthoLoad 验证 | 240 |
| Phase 3 · 2026-12-01~05 KineLoad v0.1 冻结、476 肌全链与 Grouvel LAAS 外部盲测 | 11 |
| Phase 4 · 2026-12-06~08 八基线 KineLoad v2 全量评测、Kimodo/ARDY 消融与 C2_prefix 因果闭环 | 1 |
| Phase 0 · 架构文档与无日期说明（docs / packages / reports） | 37 |

## Phase 1 · 2026-10 基线搭建、数据下载与原生评测准备 (10 份)

| 日期 | 路径 | 标题 | 来源 | KB |
| :--- | :--- | :--- | :--- | :---: |
| `2026-10-06` | `develop_logs/notes/20261006_abeh_baseline_inference_evaluation_phase.md` | A/B/E/H 五基线推理与评估阶段报告（更新至 2026-10-07） | `wd:untracked` | 14.0 |
| `2026-10-08` | `develop_logs/notes/20261008_kit_bones_supplementary_experiments.md` | KIT-ML 与 BONES-SEED 补充实验阶段报告（2026-10-08） | `wd:untracked` | 9.9 |
| `2026-10-09` | `develop_logs/notes/20261009_kingston_portable_bundle.md` | KINGSTON U 盘便携资产包交付报告（2026-10-09） | `wd:untracked` | 3.1 |
| `2026-10-25` | `develop_logs/notes/20261025_motiongen_survey_delivery.md` | MotionGen 八方法预训练实验交付 | `wd:untracked` | 4.7 |
| `2026-10-26` | `develop_logs/notes/20261026_motiongen_download_inventory.md` | MotionGen 八方法重做：新增下载资产清单 | `wd:untracked` | 9.0 |
| `2026-10-28` | `develop_logs/notes/20261028_supplement_downloads.md` | MotionGen 本轮下载清单（2026-10-28） | `wd:untracked` | 5.8 |
| `2026-10-29` | `develop_logs/notes/20261029_reference_data_recovery.md` | 4T 盘参考数据核查与更正（2026-10-29） | `wd:untracked` | 2.0 |
| `2026-10-29` | `develop_logs/notes/20261029_supplement_evidence_progress.md` | 补实验阶段记录：共同参考、跟踪与评分证据 | `wd:untracked` | 4.8 |
| `2026-10-29` | `develop_logs/notes/20261029_supplement_phase1_report.md` | MotionGen 补实验第一阶段报告（2026-10-29） | `wd:untracked` | 12.2 |
| `2026-10-31` | `develop_logs/notes/20261031_m0_v1_v5_report.md` | 20261030 下一轮实验：M0 + V1 + V5 阶段报告 | `wd:untracked` | 14.9 |

## Phase 2A · 2026-11 上旬 评测框架原型（M0/M1/E/X3/EvalKit Dev） (31 份)

| 日期 | 路径 | 标题 | 来源 | KB |
| :--- | :--- | :--- | :--- | :---: |
| `2026-11-01` | `develop_logs/notes/20261101_m1_v3_v4_report.md` | M1 / V3 / V4 / V2 结果报告（2026-11-01） | `wd:untracked` | 39.5 |
| `2026-11-01` | `develop_logs/notes/motion_retarget_andy_hiphi_source_native_stage_20261101.md` | AnDy/HiPHI source-native 全量转换阶段报告（2026-11-01） | `wd:untracked` | 1.9 |
| `2026-11-01` | `develop_logs/notes/motion_retarget_comfi_deferred_20261101.md` | COMFI 全量转换暂停记录（2026-11-01） | `wd:untracked` | 1.0 |
| `2026-11-01` | `develop_logs/notes/motion_retarget_pose_diagnosis_20261101.md` | Motion retarget 姿态异常诊断（2026-11-01） | `wd:untracked` | 8.5 |
| `2026-11-01` | `develop_logs/notes/motion_retarget_stage_report_20261101.md` | AnDy / COMFI / HiPHI → SMPL-X/MANO 阶段验收报告 | `wd:untracked` | 10.5 |
| `2026-11-02` | `develop_logs/notes/20261102_journal_design_compute.md` | 期刊稿证据结构与算力约束（2026-11-02） | `wd:untracked` | 10.3 |
| `2026-11-02` | `develop_logs/notes/motion_retarget_hiphi_object_pilot_report_20261102.md` | HiPHI 五条带物体联合 Retarget Pilot 验收报告 | `wd:untracked` | 4.0 |
| `2026-11-02` | `develop_logs/notes/motion_retarget_hiphi_object_pilot_v2_report_20261102.md` | HiPHI 带物体联合 Retarget v2 阶段报告（2026-11-02，已撤销） | `wd:untracked` | 5.9 |
| `2026-11-03` | `develop_logs/notes/e3_key_context_20261103.md` | E3 上半身工效学评估：关键上下文（2026-11-03 起生效） | `wd:untracked` | 5.4 |
| `2026-11-03` | `develop_logs/notes/motion_retarget_hiphi_object_pilot_v3_20261103.md` | HiPHI object-retarget v3 gold-sample status (2026-11-03) | `wd:untracked` | 8.2 |
| `2026-11-04` | `develop_logs/notes/20261104_x3_prereg_log.md` | X3 cross-method three-layer comparison: preregistration log | `wd:untracked` | 4.0 |
| `2026-11-05` | `develop_logs/notes/20261105_val_a_e_criterion_log.md` | val-a: E criterion calibration on AddBiomechanics (2026-11-05) | `wd:untracked` | 13.7 |
| `2026-11-06` | `develop_logs/notes/20261106_e_series_failure_retrospective.md` | E 系列推进的失败检讨（2026-11-06 00:30） | `wd:untracked` | 5.9 |
| `2026-11-06` | `develop_logs/notes/20261106_e_v2_session_handoff.md` | E 准则修正版（E v2）会话交接（2026-11-05 23:50 UTC+8） | `wd:untracked` | 16.4 |
| `2026-11-06` | `develop_logs/notes/20261106_e_v2_tau_bracket_plan.md` | E v2 阈值区间（真人 tau 与 Moco tau） | `wd:untracked` | 9.8 |
| `2026-11-07` | `develop_logs/notes/20261107_evalkit_dev_diagnosis.md` | evalkit v1-dev 开发集诊断（2026-11-07 06:50 前后） | `wd:untracked` | 2.7 |
| `2026-11-07` | `develop_logs/notes/20261107_evalkit_fit4_and_addb_paired.md` | evalkit fit -4（四肢标记点登记）开发集前后对比 + AddB 真人配对（2026-11-07 16:02） | `wd:untracked` | 4.6 |
| `2026-11-07` | `develop_logs/notes/20261107_evalkit_heldout_distribution_batch.md` | evalkit v1：留出集、分布评估（DART）、全线 smoke（2026-11-07 18:17） | `wd:untracked` | 61.7 |
| `2026-11-07` | `develop_logs/notes/20261107_evalkit_removals.md` | evalkit removals (2026-11-07) | `wd:untracked` | 1.3 |
| `2026-11-07` | `develop_logs/notes/20261107_premise_checklist.md` | 前提核查清单（2026-11-07 起，每个设计和每次超过 10 分钟的计算前逐条对照） | `wd:untracked` | 3.1 |
| `2026-11-08` | `develop_logs/notes/20261108_batch_design_decisions.md` | 大规模推理 + 评估：设计决定（2026-11-08 00:30，用户逐条确认） | `wd:untracked` | 16.2 |
| `2026-11-09` | `develop_logs/notes/20261109_batch_pipeline_runbook.md` | 大批量运行手册（batch_pipeline.py） | `wd:untracked` | 7.3 |
| `2026-11-09` | `develop_logs/notes/20261109_downloads_migration.md` | 2026-11-09 ~/Downloads 实验相关大包迁到数据盘 | `wd:untracked` | 3.0 |
| `2026-11-10` | `develop_logs/notes/20261110_batch_monitor.md` | 正式批量监控与交接：20261110_batch_main | `git:codex/benchmark-8baselines-eval-v1` | 122.3 |
| `2026-11-11` | `develop_logs/notes/20261111_evalkit_anchor_validation_plan.md` | evalkit 外部锚点验证计划（草案，2026-11-11，未登记、未运行） | `wd:untracked` | 12.3 |
| `2026-11-13` | `develop_logs/notes/20261113_batch_main_development_analysis.md` | 正式批次开发集结果解读（2026-11-13） | `wd:untracked` | 16.5 |
| `2026-11-14` | `develop_logs/notes/20261114_fid_supplement_scope_and_cost.md` | FID 补充范围与工作量核对（2026-11-14） | `wd:untracked` | 8.7 |
| `2026-11-14` | `develop_logs/notes/20261114_gold_data_alignment_analysis.md` | 基于本地下载数据的金标对齐分析（2026-11-14） | `wd:untracked` | 12.7 |
| `2026-11-15` | `develop_logs/notes/20261115_gold_k_split_and_degradation.md` | K 金标：历史使用核查、开发／留出名单与八种格式退化 | `git:codex/benchmark-8baselines-eval-v1` | 14.4 |
| `2026-11-15` | `docs/20261115_evalkit_ergo_reference_and_validation.md` | Evalkit 工效参考评分与评分一致性 | `git:codex/benchmark-8baselines-eval-v1` | 4.9 |
| `2026-11-15` | `docs/20261115_gold_modalities_download.md` | 金标补充模态下载与完整性校验 | `git:master` | 4.4 |

## Phase 2B · 2026-11 下旬 K/X 对齐、Actor Prior、Protocol D 与 OpenCap/Han/OrthoLoad 验证 (240 份)

| 日期 | 路径 | 标题 | 来源 | KB |
| :--- | :--- | :--- | :--- | :---: |
| `2026-11-16` | `develop_logs/notes/20261116_evalkit_k31_full.md` | K3.1：82 个开发窗口、八种退化完整回归 | `git:codex/benchmark-8baselines-eval-v1` | 15.2 |
| `2026-11-16` | `develop_logs/notes/20261116_evalkit_k32_development.md` | K3.2 开发阶段：肩部连续性、躯干转换与跪坐约束 | `git:codex/benchmark-8baselines-eval-v1` | 6.1 |
| `2026-11-16` | `develop_logs/notes/20261116_evalkit_k3_alignment.md` | Evalkit K3：来源约定、统一骨长对照与姿态优化 | `git:codex/benchmark-8baselines-eval-v1` | 31.8 |
| `2026-11-16` | `develop_logs/notes/20261116_evalkit_k3_rescue.md` | K3.1：局部失败修复与开发验收 | `git:codex/benchmark-8baselines-eval-v1` | 5.4 |
| `2026-11-16` | `develop_logs/notes/20261116_evalkit_k3_sources.md` | K3 来源定义核查 | `git:codex/benchmark-8baselines-eval-v1` | 8.1 |
| `2026-11-16` | `develop_logs/notes/20261116_evalkit_k_alignment_validation.md` | Evalkit K：对齐、可测性与冻结验证 | `git:codex/benchmark-8baselines-eval-v1` | 12.4 |
| `2026-11-16` | `develop_logs/notes/20261116_evalkit_k_arm_alignment.md` | K2：手臂拟合误差归因与开发修正 | `git:codex/benchmark-8baselines-eval-v1` | 9.8 |
| `2026-11-16` | `develop_logs/notes/20261116_evalkit_k_reference_audit.md` | K 验证参照审计：原始动作、退化输入与拟合结果 | `git:codex/benchmark-8baselines-eval-v1` | 11.8 |
| `2026-11-16` | `develop_logs/notes/20261116_k3_rescue_progress.md` | K3 局部失败诊断：进行中 | `git:codex/benchmark-8baselines-eval-v1` | 1.8 |
| `2026-11-17` | `develop_logs/notes/20261117_evalkit_k33_conversion_and_constraints.md` | K3.3：躯干退化转换修正与下肢模型约束核查 | `git:codex/benchmark-8baselines-eval-v1` | 11.2 |
| `2026-11-17` | `develop_logs/notes/20261117_evalkit_k34.md` | K3.4：躯干转换修复与逐指标可靠性 | `git:codex/benchmark-8baselines-eval-v1` | 7.2 |
| `2026-11-17` | `develop_logs/notes/20261117_evalkit_k35_legs.md` | 同输入屈膝修正：映射核查、分阶段拟合与接受条件 | `git:codex/benchmark-8baselines-eval-v1` | 6.8 |
| `2026-11-17` | `develop_logs/notes/20261117_evalkit_k36_domain.md` | K3.6：同输入模型域修正与离线连续求解 | `git:codex/benchmark-8baselines-eval-v1` | 7.8 |
| `2026-11-17` | `develop_logs/notes/20261117_evalkit_k37_074.md` | K3.7：074 左足残差与局部突跳的归因及修正 | `git:codex/benchmark-8baselines-eval-v1` | 9.1 |
| `2026-11-17` | `develop_logs/notes/20261117_evalkit_k38_root.md` | K3.8：074 骨盆定位、根运动与平移误差抵消 | `git:codex/benchmark-8baselines-eval-v1` | 9.8 |
| `2026-11-17` | `develop_logs/notes/20261117_evalkit_k39_progress.md` | K3.9 开发记录（进行中） | `git:codex/benchmark-8baselines-eval-v1` | 2.8 |
| `2026-11-17` | `develop_logs/notes/20261117_evalkit_k39_validation.md` | K3.9：躯干与双肩拟合的阶段验收 | `git:codex/benchmark-8baselines-eval-v1` | 7.5 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_022_knee_diagnosis.md` | K4：022／Kimodo 百余度膝角误差的来源 | `git:codex/benchmark-8baselines-eval-v1` | 8.1 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_ablation_mechanism.md` | K4：膝足恶化的阶段定位与固定面板消融 | `git:codex/benchmark-8baselines-eval-v1` | 7.2 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_ablation_results_v1.md` | K4 固定面板消融数据摘要 | `wd:untracked` | 122.7 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_candidate_probe.md` | K4 候选功能核验：完整窗口 000 / Kimodo | `git:codex/benchmark-8baselines-eval-v1` | 2.7 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_execution_state.md` | K4 当前执行状态与后续入口 | `git:codex/benchmark-8baselines-eval-v1` | 2.6 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_independent_domain_authorization.md` | 独立运动学模型范围：授权与实验登记 | `git:codex/benchmark-8baselines-eval-v1` | 10.8 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_input_and_baseline.md` | K4 输入接通与共同基准 | `git:codex/benchmark-8baselines-eval-v1` | 3.6 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_multistart_optimization.md` | K4：多初值、骨盆方向与标记注册的配对优化 | `git:codex/benchmark-8baselines-eval-v1` | 5.3 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_strict_head_domain_stage1.md` | K4 严格逐窗口验收、头颈链和约束来源诊断：阶段一 | `git:codex/benchmark-8baselines-eval-v1` | 4.7 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_strict_stage2_limits_and_remaining.md` | K4 原模型范围、固定头颈附着与剩余问题 | `git:codex/benchmark-8baselines-eval-v1` | 4.9 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_strict_stage3_checkpoint.md` | K4 阶段三：完整检查窗口、头颈附着及074可达性 | `git:codex/benchmark-8baselines-eval-v1` | 4.8 |
| `2026-11-17` | `develop_logs/notes/20261117_k4_supplement_022_ablation_v1.md` | K4 固定面板消融数据摘要 | `git:codex/benchmark-8baselines-eval-v1` | 16.6 |
| `2026-11-17` | `develop_logs/notes/20261117_k_motion_visualization.md` | K 开发动作的四组同步动画 | `git:codex/benchmark-8baselines-eval-v1` | 1.9 |
| `2026-11-17` | `develop_logs/notes/20261117_k_phase_analysis.md` | 动画对应的躯干与下肢阶段偏差 | `wd:untracked` | 6.3 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_017_target_balance.md` | 017 目标权衡、074 时序回归与统一候选选择（2026-11-18） | `git:codex/benchmark-8baselines-eval-v1` | 12.0 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_budget_full_regression.md` | K4：656 路固定开发回归 | `wd:untracked` | 1.3 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_eight_workers_live.md` | K4：八进程调度与动态报告 | `git:codex/benchmark-8baselines-eval-v1` | 1.7 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_failure_closure.md` | K4新增失败闭环：独立优化版本 | `git:codex/benchmark-8baselines-eval-v1` | 73.8 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_failure_followup_v1.md` | K4 独立候选版本：足踝、跨关节连续性与位置输入几何 | `git:codex/benchmark-8baselines-eval-v1` | 11.1 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_first11_failure_analysis.md` | K4 首批 11 路未通过：动作、超标部位与原因核查 | `git:codex/benchmark-8baselines-eval-v1` | 9.5 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_full_candidate_ablation.md` | K4 完整候选对照：独立验收与选择器效果分列 | `git:codex/benchmark-8baselines-eval-v1` | 6.2 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_full_regression.md` | K4：656 路固定开发回归 | `git:codex/benchmark-8baselines-eval-v1` | 4.3 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_full_regression_launch.md` | K4：656 路完整开发回归启动与口径核验 | `git:codex/benchmark-8baselines-eval-v1` | 3.8 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_native_074_070_optimization.md` | 074 骨盆与 070 手臂：原生拟合、插值和保存回读的独立验收（2026-11-18） | `git:codex/benchmark-8baselines-eval-v1` | 11.4 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_rotation_visualization_update.md` | K4 全身旋转插值可视化更新（2026-11-18） | `git:codex/benchmark-8baselines-eval-v1` | 2.3 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_subagent_monitor.md` | K4既有实验监控接续 | `wd:untracked` | 28.9 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_unified_full_regression.md` | K4：656 路固定开发回归 | `git:codex/benchmark-8baselines-eval-v1` | 1.3 |
| `2026-11-18` | `develop_logs/notes/20261118_k4_whole_body_rotation_audit.md` | K4 全身旋转插值核查与误差归因（2026-11-18） | `git:codex/benchmark-8baselines-eval-v1` | 14.1 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_077_ardy_readonly_analysis.md` | 077 ARDy：原生拟合时序失效的只读归因 | `wd:untracked` | 6.1 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_error_distribution.md` | 124路快照：通过候选的窗口误差分布 | `git:codex/benchmark-8baselines-eval-v1` | 5.0 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_gpu_acceptance_v2.md` | K4 GPU：初值来源差异单列与后续性能消融 | `git:codex/benchmark-8baselines-eval-v1` | 3.0 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_gpu_continuity_performance.md` | K4 GPU：单帧差异与连续状态传播诊断 | `git:codex/benchmark-8baselines-eval-v1` | 3.3 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_gpu_cpu_paired.md` | CPU / GPU 同候选 F−R 配对 | `git:codex/k4-gpu-engineering-20261119` | 1.9 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_gpu_detailed_report.md` | K4 GPU 实验详细报告 | `git:codex/k4-gpu-engineering-20261119` | 2.0 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_gpu_engineering.md` | K4 GPU 工程化：CPU 算法一致性 | `git:codex/benchmark-8baselines-eval-v1` | 5.3 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_gpu_panel40_complete.md` | K4 GPU CPU算法一致性：40项完整配对 | `git:codex/benchmark-8baselines-eval-v1` | 3.6 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_gpu_status_report.md` | K4 GPU一致性与处理速度报告 | `git:codex/benchmark-8baselines-eval-v1` | 4.3 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_gpu_timing_p95.md` | K4 GPU：线性求解占比、逐窗口P95与剩余耗时 | `git:codex/benchmark-8baselines-eval-v1` | 2.5 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_method_atlas.md` | K4 方法图谱与批处理边界 | `git:codex/benchmark-8baselines-eval-v1` | 8.1 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_population_comparison_383.md` | K4：383路完整消融的分布与互补关系复核 | `wd:untracked` | 9.4 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_population_comparison_analysis.md` | 全部候选与互补方法全部重构：固定124路分布分析 | `wd:untracked` | 5.9 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_results_interpretation.md` | K4 候选消融与 GPU 独立验证：阶段解读 | `wd:untracked` | 5.1 |
| `2026-11-19` | `develop_logs/notes/20261119_k4_torch_acceleration.md` | K4 Torch/GPU 独立加速：计算迁移阶段 | `git:codex/k4-gpu-engineering-20261119` | 11.2 |
| `2026-11-20` | `develop_logs/notes/20261120_k4_619_route_scatter.md` | K4：619条完整路线误差散点 | `wd:untracked` | 1.4 |
| `2026-11-20` | `develop_logs/notes/20261120_k4_andy_head_selector_cutover.md` | Andy头胸D-only加速与节点续跑 | `git:codex/benchmark-8baselines-eval-v1` | 4.9 |
| `2026-11-20` | `develop_logs/notes/20261120_k4_andy_runtime_audit.md` | Andy头胸测试耗时核查 | `git:codex/benchmark-8baselines-eval-v1` | 2.4 |
| `2026-11-20` | `develop_logs/notes/20261120_k4_andy_test.md` | Andy头胸测试：实测参考、模板上下文与冻结K4 | `git:codex/benchmark-8baselines-eval-v1` | 7.0 |
| `2026-11-20` | `develop_logs/notes/20261120_k4_cpu_final_analysis.md` | K4 CPU全量消融与D-only选择器：完成分析 | `git:codex/benchmark-8baselines-eval-v1` | 4.8 |
| `2026-11-20` | `develop_logs/notes/20261120_k4_gpu_pause_and_cpu_selector_review.md` | GPU暂停与CPU选择器回顾 | `git:codex/benchmark-8baselines-eval-v1` | 1.2 |
| `2026-11-20` | `develop_logs/notes/20261120_k4_selector_replay.md` | K4 D-only选择器落盘回放 | `git:codex/benchmark-8baselines-eval-v1` | 4.8 |
| `2026-11-20` | `develop_logs/notes/20261120_k4_test_composition.md` | K4 test构成与运行前核查 | `git:codex/benchmark-8baselines-eval-v1` | 3.8 |
| `2026-11-20` | `develop_logs/notes/20261120_k4_test_launch.md` | K4 test：冻结提前接受与中央窗口 | `git:codex/benchmark-8baselines-eval-v1` | 3.4 |
| `2026-11-21` | `develop_logs/notes/20261121_k4_andy_parallel.md` | 电视完成后将Andy提高至14个worker | `git:codex/benchmark-8baselines-eval-v1` | 2.7 |
| `2026-11-21` | `develop_logs/notes/20261121_k4_development_summary_and_residual_handoff.md` | K4开发总结与残余力对齐交接 | `git:codex/benchmark-8baselines-eval-v1` | 21.9 |
| `2026-11-21` | `develop_logs/notes/20261121_k4_tv_failure_analysis.md` | 电视test：88路未通过的原因审查 | `git:codex/benchmark-8baselines-eval-v1` | 10.3 |
| `2026-11-22` | `develop_logs/notes/20261122_k4_han_parameter_alignment_smoke.md` | Han KX-dev：冻结 K4 参数对齐 pilot | `git:codex/benchmark-8baselines-eval-v1` | 5.5 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_C3D_native_geometry.md` | Andy C3D 对原生共同定义的独立几何检查 | `git:codex/benchmark-8baselines-eval-v1` | 2.3 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_Xsens_5mm_admission.md` | Andy Xsens 的 5 mm 来源准入 | `git:codex/benchmark-8baselines-eval-v1` | 2.2 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_Xsens_original_source.md` | Andy Xsens 原始来源全量读取与固定几何核查 | `git:codex/benchmark-8baselines-eval-v1` | 3.1 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_admitted_full_validation.md` | A：Andy 剔除策略落到实际入口与完整保留集 | `git:codex/benchmark-8baselines-eval-v1` | 2.1 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_common_calibration.md` | Andy：补全共同头部标定并核对全量原值 | `git:codex/benchmark-8baselines-eval-v1` | 3.3 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_current_metrics.md` | Andy 当前 A 开发指标（固定表面模板） | `git:codex/benchmark-8baselines-eval-v1` | 2.7 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_geometry_interpretation_audit.md` | Andy 关节对应与来源几何一致性检查的关系 | `git:codex/benchmark-8baselines-eval-v1` | 4.0 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_head_consistency.md` | Andy：原始头部点位一致性及标签假设排查 | `git:codex/benchmark-8baselines-eval-v1` | 2.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_native_component_audit.md` | Andy 原生模型：逐点定义、微扰与负例验收 | `git:codex/benchmark-8baselines-eval-v1` | 1.8 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_native_first_full_motion.md` | Andy 原生结构：首条完整动作的直接 OSIM 核验 | `git:codex/benchmark-8baselines-eval-v1` | 2.4 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_native_identity_continuation.md` | Andy 原生来源身份校验修复与继续登记 | `git:codex/benchmark-8baselines-eval-v1` | 2.7 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_native_source_disposition.md` | Andy 原生 MVNX 的独立来源处置 | `git:codex/benchmark-8baselines-eval-v1` | 1.4 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_native_source_recovery.md` | Andy 原生定义补齐阶段 | `git:codex/benchmark-8baselines-eval-v1` | 2.0 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_native_translation_semantics.md` | Andy 原生关节平移语义与完整位姿读入 | `git:codex/benchmark-8baselines-eval-v1` | 2.2 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_optical_stage9.md` | A 阶段九：Andy 双源语义修复与共同光学标定 | `git:codex/benchmark-8baselines-eval-v1` | 2.8 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_pelvis_source_quarantine.md` | Andy 原始骨盆语义缺陷隔离与保留指标 | `git:codex/benchmark-8baselines-eval-v1` | 4.4 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_serialization_geometry.md` | Andy 固定局部几何：以序列化误差界替代经验阈值 | `git:codex/benchmark-8baselines-eval-v1` | 2.3 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_shared_native_actor.md` | Andy 共同原生模型：首位演员全动作核验 | `git:codex/benchmark-8baselines-eval-v1` | 2.8 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Andy_source_admission.md` | A：Andy 完整目录的源质量准入 | `git:codex/benchmark-8baselines-eval-v1` | 1.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_BVH_active_catalog.md` | BVH 新准入范围、共同模型与实际来源绑定 | `git:codex/benchmark-8baselines-eval-v1` | 3.5 |
| `2026-11-25` | `develop_logs/notes/20261125_A_BVH_baseline_audit_registration.md` | BVH 与八基线结论审计：定义和复算登记 | `git:codex/benchmark-8baselines-eval-v1` | 3.4 |
| `2026-11-25` | `develop_logs/notes/20261125_A_BVH_baseline_conclusion_audit.md` | BVH 与八基线结论审计 | `git:codex/benchmark-8baselines-eval-v1` | 6.7 |
| `2026-11-25` | `develop_logs/notes/20261125_A_FallingHeads_planar_sources.md` | A 层 Falling Heads：完整二维来源、共同标记几何与投影验证 | `git:codex/benchmark-8baselines-eval-v1` | 3.1 |
| `2026-11-25` | `develop_logs/notes/20261125_A_GrandChallenge_original_sources.md` | Grand Challenge：全量来源、共同身份与跨动作映射迭代 | `git:codex/benchmark-8baselines-eval-v1` | 4.2 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Grouvel_LAAS_original_optical.md` | A 层 Grouvel / LAAS：全量来源、共同标记几何与失败证据 | `git:codex/benchmark-8baselines-eval-v1` | 3.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Han_B3D_5mm_admission.md` | Han B3D 的 5 mm 演员准入规则 | `git:codex/benchmark-8baselines-eval-v1` | 2.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Han_complete_source_replay.md` | Han 全量源模型回放与共同演员几何核查 | `git:codex/benchmark-8baselines-eval-v1` | 4.3 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Han_full_optical_validation.md` | Han 原始光学全量验证 | `git:codex/benchmark-8baselines-eval-v1` | 2.6 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Han_head_chirality.md` | Han 原始头簇方向异常：全量归因第一阶段 | `git:codex/benchmark-8baselines-eval-v1` | 2.8 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Han_optical_source_admission.md` | Han 光学：长尾源缺陷隔离与入口落实 | `git:codex/benchmark-8baselines-eval-v1` | 3.2 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Han_optical_stage8.md` | A 阶段八：Han 原始光学数据的共同标定 | `git:codex/benchmark-8baselines-eval-v1` | 2.7 |
| `2026-11-25` | `develop_logs/notes/20261125_A_Han_retained_revalidation.md` | Han 光学隔离后的全量重验 | `git:codex/benchmark-8baselines-eval-v1` | 1.7 |
| `2026-11-25` | `develop_logs/notes/20261125_A_HumanML_adapter_retention.md` | A 层入口修复：MotionLCM、OmniControl 原始特征保留 | `git:codex/benchmark-8baselines-eval-v1` | 2.7 |
| `2026-11-25` | `develop_logs/notes/20261125_A_HumanML_author_body.md` | HumanML：作者来源共同体型与 OSIM 原生映射 | `git:codex/benchmark-8baselines-eval-v1` | 3.5 |
| `2026-11-25` | `develop_logs/notes/20261125_A_HumanML_native_rotation_channels.md` | MotionLCM / OmniControl 完整 HumanML 旋转通道对齐 | `git:codex/benchmark-8baselines-eval-v1` | 3.4 |
| `2026-11-25` | `develop_logs/notes/20261125_A_HumanML_observable_mapping.md` | HumanML 旋转字段的真实可观测映射 | `git:codex/benchmark-8baselines-eval-v1` | 2.7 |
| `2026-11-25` | `develop_logs/notes/20261125_A_NeckPerturbation_original_channels.md` | A 层颈部扰动来源：全量原始通道核对与可用资格 | `git:codex/benchmark-8baselines-eval-v1` | 3.0 |
| `2026-11-25` | `develop_logs/notes/20261125_A_OpenCap_girdle_hypothesis.md` | A 层肩带结构迭代：固定肩点运动弧未获验收 | `git:codex/benchmark-8baselines-eval-v1` | 2.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_OpenCap_original_optical.md` | OpenCap 原始光学来源与模型对应核查 | `git:codex/benchmark-8baselines-eval-v1` | 3.3 |
| `2026-11-25` | `develop_logs/notes/20261125_A_OpenCap_provided_models.md` | A：OpenCap 数据集提供的共同演员模型与原始动作 | `git:codex/benchmark-8baselines-eval-v1` | 3.3 |
| `2026-11-25` | `develop_logs/notes/20261125_A_OrthoLoad_deferred_TODO.md` | OrthoLoad：用户指定本轮跳过，保留前置 TODO | `git:codex/benchmark-8baselines-eval-v1` | 1.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_OrthoLoad_reference_scope.md` | A 层 OrthoLoad 原始参考范围核验 | `git:codex/benchmark-8baselines-eval-v1` | 1.8 |
| `2026-11-25` | `develop_logs/notes/20261125_A_actor_reconciliation_stage4.md` | A 阶段四：跨动作及固定 rig 框架修复检验 | `git:codex/benchmark-8baselines-eval-v1` | 3.2 |
| `2026-11-25` | `develop_logs/notes/20261125_A_actual_actor_pairing.md` | 真实基线体型与保留 BVH 演员的显式配对 | `git:codex/benchmark-8baselines-eval-v1` | 2.1 |
| `2026-11-25` | `develop_logs/notes/20261125_A_actual_recordings_stage6.md` | A 阶段六：真实基线输出回放 | `git:codex/benchmark-8baselines-eval-v1` | 2.4 |
| `2026-11-25` | `develop_logs/notes/20261125_A_admitted_BVH_common_models.md` | 保留 BVH 的共同演员和框架映射：16/16 通过 | `git:codex/benchmark-8baselines-eval-v1` | 3.4 |
| `2026-11-25` | `develop_logs/notes/20261125_A_articulated_actor_stage1.md` | A 模型构建阶段 1：肩带、头颈进入 OSIM | `git:codex/benchmark-8baselines-eval-v1` | 2.5 |
| `2026-11-25` | `develop_logs/notes/20261125_A_baseline_world_bindings.md` | A：八基线的显式世界坐标与观测通路 | `git:codex/benchmark-8baselines-eval-v1` | 2.1 |
| `2026-11-25` | `develop_logs/notes/20261125_A_concrete_object_contracts.md` | A 具体对象与验收契约登记 | `git:codex/benchmark-8baselines-eval-v1` | 1.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_continuous_ROM.md` | A：批准 ROM 的连续表示与独立验证 | `git:codex/benchmark-8baselines-eval-v1` | 2.4 |
| `2026-11-25` | `develop_logs/notes/20261125_A_contract_v4_Han_boundary.md` | A 契约 v4：Han B3D 来源处置与影响边界 | `git:codex/benchmark-8baselines-eval-v1` | 2.4 |
| `2026-11-25` | `develop_logs/notes/20261125_A_current_requirements_reconciliation.md` | A 当前对象与旧模型替代登记 | `git:codex/benchmark-8baselines-eval-v1` | 2.5 |
| `2026-11-25` | `develop_logs/notes/20261125_A_dashboard_card_scope_correction.md` | 进度页修改范围纠正 | `git:codex/benchmark-8baselines-eval-v1` | 1.0 |
| `2026-11-25` | `develop_logs/notes/20261125_A_dashboard_connection_recovery.md` | A 进度页连接恢复 | `git:codex/benchmark-8baselines-eval-v1` | 1.3 |
| `2026-11-25` | `develop_logs/notes/20261125_A_dashboard_current_metrics.md` | A 层进度页：具体误差与同分母候选比较 | `git:codex/benchmark-8baselines-eval-v1` | 2.7 |
| `2026-11-25` | `develop_logs/notes/20261125_A_dashboard_live_phases.md` | A 看板：准入、保留与真实运行进度 | `git:codex/benchmark-8baselines-eval-v1` | 1.6 |
| `2026-11-25` | `develop_logs/notes/20261125_A_dashboard_source_scopes.md` | 进度页明确演员来源与工作阶段 | `git:codex/benchmark-8baselines-eval-v1` | 1.4 |
| `2026-11-25` | `develop_logs/notes/20261125_A_deferred_observation_probe_freeze.md` | 非主线观测探针封存 | `git:codex/benchmark-8baselines-eval-v1` | 0.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_discipline_repository_kx_audit.md` | A 层开发纪律、仓库维护与 K/X/KX 契约审计 | `git:codex/benchmark-8baselines-eval-v1` | 10.2 |
| `2026-11-25` | `develop_logs/notes/20261125_A_fixed_observation_frame_implementation.md` | A：固定局部观测映射的实现与 Andy 新登记 | `git:codex/benchmark-8baselines-eval-v1` | 2.3 |
| `2026-11-25` | `develop_logs/notes/20261125_A_fixed_segment_frames.md` | A：固定胸廓、骨盆框架的实现与验证 | `git:codex/benchmark-8baselines-eval-v1` | 2.0 |
| `2026-11-25` | `develop_logs/notes/20261125_A_gold_actor_status.md` | 金标演员当前准入与 A 对齐状态 | `git:codex/benchmark-8baselines-eval-v1` | 8.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_humanml_points_stage3.md` | A 阶段三：两个 HumanML 真实位置通道 | `git:codex/benchmark-8baselines-eval-v1` | 2.1 |
| `2026-11-25` | `develop_logs/notes/20261125_A_live_dashboard.md` | A 实时进度页 | `git:codex/benchmark-8baselines-eval-v1` | 2.2 |
| `2026-11-25` | `develop_logs/notes/20261125_A_mapping_target_correction.md` | A 层映射对象与结论口径纠正 | `git:codex/benchmark-8baselines-eval-v1` | 3.6 |
| `2026-11-25` | `develop_logs/notes/20261125_A_native_assets_stage2.md` | A 阶段二：真实基线资产进入 OSIM | `git:codex/benchmark-8baselines-eval-v1` | 2.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_native_formats_stage7.md` | A 阶段七：CLoSD DOF 与 Kimodo BVH 框架 | `git:codex/benchmark-8baselines-eval-v1` | 1.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_optical_shape_diagnosis.md` | A：原始光学标记的刚性距离检验 | `git:codex/benchmark-8baselines-eval-v1` | 2.5 |
| `2026-11-25` | `develop_logs/notes/20261125_A_progress_and_blocking_evidence.md` | A 推进记录与尚未满足的验收条件 | `git:codex/benchmark-8baselines-eval-v1` | 5.2 |
| `2026-11-25` | `develop_logs/notes/20261125_A_raw_reference_separation.md` | A 原始参考读取与旧 K 容器分离 | `git:codex/benchmark-8baselines-eval-v1` | 1.6 |
| `2026-11-25` | `develop_logs/notes/20261125_A_rig_frame_stage5.md` | A 阶段五：固定局部框架修复 | `git:codex/benchmark-8baselines-eval-v1` | 1.8 |
| `2026-11-25` | `develop_logs/notes/20261125_A_round_gate_with_OrthoLoad_TODO.md` | 本轮 A：附 OrthoLoad TODO 的门禁已实现 | `git:codex/benchmark-8baselines-eval-v1` | 1.8 |
| `2026-11-25` | `develop_logs/notes/20261125_A_scalar_ROM_source_semantics.md` | 已批准标量 ROM 的坐标与局部框架验收 | `git:codex/benchmark-8baselines-eval-v1` | 1.9 |
| `2026-11-25` | `develop_logs/notes/20261125_A_scene_quality_and_Y_up.md` | 场景坐标质量与 Y-up 核查 | `git:codex/benchmark-8baselines-eval-v1` | 2.1 |
| `2026-11-25` | `develop_logs/notes/20261125_A_source_admission.md` | A 层源数据准入：按用户授权排除问题数据 | `git:codex/benchmark-8baselines-eval-v1` | 2.2 |
| `2026-11-25` | `develop_logs/notes/20261125_A_source_definition_consistency.md` | A：原始定义与运动自洽核查 | `git:codex/benchmark-8baselines-eval-v1` | 2.9 |
| `2026-11-25` | `develop_logs/notes/20261125_BVH_actor_geometry_distribution.md` | BVH 同演员骨架差异：总体稳定，少数演员成段变化 | `git:codex/benchmark-8baselines-eval-v1` | 4.5 |
| `2026-11-25` | `develop_logs/notes/20261125_k5_legacy_freeze_index.md` | K5 旧版冻结与复现索引 | `git:codex/benchmark-8baselines-eval-v1` | 2.5 |
| `2026-11-25` | `develop_logs/notes/20261125_osim_alignment_A_failure_report.md` | OSIM 对齐 A 阶段：实现、反例与未完成项 | `git:codex/benchmark-8baselines-eval-v1` | 8.3 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_C3D_fixed_observation_mapping.md` | Andy C3D 固定观测映射与独立点验证 | `git:codex/benchmark-8baselines-eval-v1` | 3.3 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_C3D_frozen_owner_mapping.md` | Andy C3D：固定归属进入实际转换 | `git:codex/benchmark-8baselines-eval-v1` | 4.3 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_C3D_point_ownership.md` | Andy C3D：冻结点归属的条件推断 | `git:codex/benchmark-8baselines-eval-v1` | 2.9 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_QTM_acquisition_evidence.md` | Andy 原始采集证据：QTM 获取及读取登记 | `git:codex/benchmark-8baselines-eval-v1` | 2.6 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_QTM_full_evidence.md` | Andy 全量 QTM 原始证据与采集会话 | `git:codex/benchmark-8baselines-eval-v1` | 2.6 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_all_marker_admission.md` | Andy 原始光学标记检查补齐与来源处置 | `git:codex/benchmark-8baselines-eval-v1` | 2.7 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_common_actor_features.md` | Andy 共同演员：完整旋转链与肩髋特征绑定 | `git:codex/benchmark-8baselines-eval-v1` | 3.0 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_complete_observation_transport.md` | Andy 完整局部观测转换：全量数值结果 | `git:codex/benchmark-8baselines-eval-v1` | 2.5 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_cross_source_fixed_sites.md` | Andy 共同演员上的固定光学观测点：首轮结果与修复 | `git:codex/benchmark-8baselines-eval-v1` | 2.7 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_current_source_views.md` | Andy 新准入后的当前对象与证据复用 | `git:codex/benchmark-8baselines-eval-v1` | 2.2 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_fixed_rotation_necessity.md` | Andy：固定框架变换的必要条件核验 | `git:codex/benchmark-8baselines-eval-v1` | 3.6 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_fixed_surface_calibration.md` | Andy 固定表面框架标定：共同模型已扩大，完整验收仍未通过 | `git:codex/benchmark-8baselines-eval-v1` | 3.1 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_head_source_correspondence.md` | Andy：原始头部左右对应核验 | `git:codex/benchmark-8baselines-eval-v1` | 1.8 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_native_angle_failure.md` | Andy 原生关节角全量读取及直接欧拉假设的失败 | `git:codex/benchmark-8baselines-eval-v1` | 2.5 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_native_angle_mapping.md` | Andy 原生关节角固定映射：全量开发复验通过 | `git:codex/benchmark-8baselines-eval-v1` | 4.0 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_native_entry_repair.md` | 来源除名与共同模型定义解耦 | `git:codex/benchmark-8baselines-eval-v1` | 1.6 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_optical_observation_mapping.md` | Andy 原始光学到共同 OSIM 的直接观测转换 | `git:codex/benchmark-8baselines-eval-v1` | 3.8 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_optical_shape_and_attachment.md` | Andy：光学点簇形状与固定坐标变换分别标定 | `git:codex/benchmark-8baselines-eval-v1` | 5.5 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_original_clocks.md` | Andy 原始时钟与导出身份 | `git:codex/benchmark-8baselines-eval-v1` | 2.3 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_publisher_protocol_binding.md` | Andy 作者原始采集协议与当前数据的绑定 | `git:codex/benchmark-8baselines-eval-v1` | 2.9 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_root_independent_relations.md` | Andy：隔离骨盆参考后的关系核验 | `git:codex/benchmark-8baselines-eval-v1` | 2.1 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_scapular_marker_and_evidence_reuse.md` | Andy 肩胛区域标记修正与按依赖复用验证 | `git:codex/benchmark-8baselines-eval-v1` | 4.9 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_shared_model_binding.md` | Andy 共用模型与来源身份绑定 | `git:codex/benchmark-8baselines-eval-v1` | 2.1 |
| `2026-11-26` | `develop_logs/notes/20261126_A_Andy_timecode_and_remaining_alignment.md` | Andy 时钟解释复核与当前对齐边界 | `git:codex/benchmark-8baselines-eval-v1` | 3.0 |
| `2026-11-26` | `develop_logs/notes/20261126_A_modality_scope_correction.md` | A 主线纠正：模态分离与表征映射资格 | `git:codex/benchmark-8baselines-eval-v1` | 2.4 |
| `2026-11-27` | `develop_logs/notes/20261127_a_to_k_contract_and_baselines_binding.md` | A→K 构型交接契约与八基线 scoped 绑定 | `git:codex/benchmark-8baselines-eval-v1` | 9.9 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_5124_multistart_control.md` | Andy/5124：43 帧只读 multi-start 与刚体几何归因 | `git:codex/benchmark-8baselines-eval-v1` | 10.5 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_bvh_closure_summary.md` | Andy 光学与 BVH 收口汇总 | `git:codex/benchmark-8baselines-eval-v1` | 7.2 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_optical_certificates_and_policy.md` | Andy 光学 Step 1b：统一契约、A1 处置与限定范围发证 | `git:codex/benchmark-8baselines-eval-v1` | 8.4 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_optical_closure_checks.md` | 20261127_andy_optical_closure_checks | `git:codex/benchmark-8baselines-eval-v1` | 9.9 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_pig_2274_results.md` | Andy 光学 PiG 17 段追踪模型：2274 实施与对比报告 | `git:codex/benchmark-8baselines-eval-v1` | 9.6 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_pig_2274_v3_readonly_diagnosis.md` | 20261127_andy_pig_2274_v3_readonly_diagnosis | `git:codex/benchmark-8baselines-eval-v1` | 15.3 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_pig_anchor_initialization.md` | 2274 追踪框架原点与关节锚点的分离 | `git:codex/benchmark-8baselines-eval-v1` | 1.1 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_pig_contract.md` | Andy PiG 追踪模板登记 | `git:codex/benchmark-8baselines-eval-v1` | 1.0 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_pig_decoupled_engineering_results.md` | 20261127_andy_pig_decoupled_engineering_results | `git:codex/benchmark-8baselines-eval-v1` | 11.9 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_pig_first_run.md` | 2274 PiG 首轮诊断与数值修正依据 | `git:codex/benchmark-8baselines-eval-v1` | 1.4 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_pig_implementation.md` | 2274 PiG 实施前验证 | `git:codex/benchmark-8baselines-eval-v1` | 1.4 |
| `2026-11-27` | `develop_logs/notes/20261127_andy_source_cause_review.md` | Andy 全员既有结果：只读病因诊断 | `git:codex/benchmark-8baselines-eval-v1` | 9.3 |
| `2026-11-27` | `develop_logs/notes/20261127_bvh_public_ROM_closure.md` | BVH 保留演员公共特征与证书收口 | `git:codex/benchmark-8baselines-eval-v1` | 2.0 |
| `2026-11-27` | `develop_logs/notes/20261127_dashboard_actor_cards_fix.md` | 演员明细卡片更新修复 | `git:codex/benchmark-8baselines-eval-v1` | 1.8 |
| `2026-11-27` | `develop_logs/notes/20261127_han_opencap_prescreen_and_tree_design.md` | Han / OpenCap：纯源预筛与零耦合固定树审阅 | `git:codex/benchmark-8baselines-eval-v1` | 19.4 |
| `2026-11-27` | `develop_logs/notes/20261127_k5_core_architecture.md` | Step 1.5 活跃架构索引 | `git:codex/benchmark-8baselines-eval-v1` | 4.4 |
| `2026-11-27` | `develop_logs/notes/20261127_k5_core_consolidation.md` | Step 1.5：复用内核收整交接 | `git:codex/benchmark-8baselines-eval-v1` | 7.4 |
| `2026-11-27` | `develop_logs/notes/20261127_optical_articulated_first_actor_results.md` | Andy 光学：方法纠偏及第一份全身铰链 IK 结果 | `git:codex/benchmark-8baselines-eval-v1` | 10.0 |
| `2026-11-27` | `develop_logs/notes/20261127_optical_articulated_method_correction.md` | Andy 光学：全身铰链方法纠偏 | `git:codex/benchmark-8baselines-eval-v1` | 1.6 |
| `2026-11-27` | `develop_logs/notes/20261127_optical_cross_action_necessary_conditions.md` | 光学固定映射：源内分组、姿态覆盖和跨动作必要条件 | `git:codex/benchmark-8baselines-eval-v1` | 3.5 |
| `2026-11-27` | `develop_logs/notes/20261127_optical_fixed_mapping_iteration.md` | Andy 光学独立模型与固定映射开发验证（2026-11-27） | `git:codex/benchmark-8baselines-eval-v1` | 6.3 |
| `2026-11-27` | `develop_logs/notes/20261127_optical_global_ik_implementation.md` | 光学完整关节链 IK 与联合标定实现 | `git:codex/benchmark-8baselines-eval-v1` | 2.2 |
| `2026-11-27` | `develop_logs/notes/20261127_optical_native_lower_chain.md` | 整身光学 IK：原生下肢链工作域修正 | `git:codex/benchmark-8baselines-eval-v1` | 1.6 |
| `2026-11-27` | `develop_logs/notes/20261127_optical_quality_implementation.md` | 原始光学质量掩码和短缺口修复 | `git:codex/benchmark-8baselines-eval-v1` | 2.2 |
| `2026-11-27` | `develop_logs/notes/20261127_optical_rigid_rotation_mask_correction.md` | 防止将真实刚体旋转误标为坏观测 | `git:codex/benchmark-8baselines-eval-v1` | 1.5 |
| `2026-11-27` | `develop_logs/notes/20261127_optical_scalar_binding_and_source_sessions.md` | 光学整链接入：限位符号修正和909独立源核查 | `git:codex/benchmark-8baselines-eval-v1` | 1.7 |
| `2026-11-28` | `develop_logs/notes/20261128_dev_actor_projection_pilot.md` | 2026-11-28：两位 Dev 演员构型投影打样 | `git:codex/benchmark-8baselines-eval-v1` | 7.9 |
| `2026-11-28` | `develop_logs/notes/20261128_dev_actor_projection_pilot_v2.md` | 2026-11-28：两位 Dev 演员 v2 单因素投影闭环 | `git:codex/benchmark-8baselines-eval-v1` | 9.8 |
| `2026-11-28` | `develop_logs/notes/20261128_grand_challenge_lowerlimb_cert_v1.md` | Grand Challenge 下肢 7 段正式收口 | `git:codex/benchmark-8baselines-eval-v1` | 9.5 |
| `2026-11-28` | `develop_logs/notes/20261128_grand_challenge_lowerlimb_prep_v1.md` | Grand Challenge 下肢 7 段源处置与生产预登记 | `git:codex/benchmark-8baselines-eval-v1` | 14.4 |
| `2026-11-28` | `develop_logs/notes/20261128_grand_challenge_prescreen_v1.md` | Grand Challenge 光学全量纯源预筛与树/膝载荷配对审阅 | `git:codex/benchmark-8baselines-eval-v1` | 25.5 |
| `2026-11-28` | `develop_logs/notes/20261128_han_opencap_fail_forensics.md` | Han / OpenCap FAIL 只读归因审阅（2026-11-28） | `git:codex/benchmark-8baselines-eval-v1` | 19.4 |
| `2026-11-28` | `develop_logs/notes/20261128_han_optical_certificates.md` | Han 光学：固定树全量实测与 scoped A 门禁 | `git:codex/benchmark-8baselines-eval-v1` | 6.4 |
| `2026-11-28` | `develop_logs/notes/20261128_han_optical_certificates_v2.md` | Han 光学 v2：三动作标定、89/6 角色与 scoped A 收口 | `git:codex/benchmark-8baselines-eval-v1` | 13.6 |
| `2026-11-28` | `develop_logs/notes/20261128_han_pelvis_controls_cd.md` | Han s001 / s006：胸腰平移释放 C 与三动作标定 D | `git:codex/benchmark-8baselines-eval-v1` | 13.9 |
| `2026-11-28` | `develop_logs/notes/20261128_han_pelvis_tug_of_war_forensics.md` | Han 骨盆三向闭合与单枢轴可行性诊断 | `git:codex/benchmark-8baselines-eval-v1` | 15.7 |
| `2026-11-28` | `develop_logs/notes/20261128_han_s001_s006_ablation.md` | Han s001 / s006：固定锚点先验与 89/6 角色分层对照 | `git:codex/benchmark-8baselines-eval-v1` | 11.5 |
| `2026-11-28` | `develop_logs/notes/20261128_han_s005_budget200_closure.md` | Han s005：仅将校准上限 100 → 200 的收口复核 | `git:codex/benchmark-8baselines-eval-v1` | 6.9 |
| `2026-11-28` | `develop_logs/notes/20261128_opencap_optical_certificates.md` | OpenCap 光学：14 段固定树全量实测与 scoped A 证书 | `git:codex/benchmark-8baselines-eval-v1` | 6.6 |
| `2026-11-28` | `develop_logs/notes/20261128_opencap_subject11_closure.md` | OpenCap subject11 单条源隔离与 scoped A 收官 | `git:codex/benchmark-8baselines-eval-v1` | 4.6 |
| `2026-11-28` | `develop_logs/notes/20261128_pilot_projection_forensics.md` | 2026-11-28：两位投影打样的只读病因拆解 | `git:codex/benchmark-8baselines-eval-v1` | 9.1 |
| `2026-11-28` | `develop_logs/notes/20261128_pilot_subtalar_and_task_domain.md` | 两位 Dev 演员距下原生域解锁与任务场景开发集超域账本 | `git:codex/benchmark-8baselines-eval-v1` | 12.7 |
| `2026-11-28` | `develop_logs/notes/20261128_pilot_temporal_and_subtalar_final.md` | 两位 Dev 因果时序与 subtalar 终审对照（2026-11-28） | `git:codex/benchmark-8baselines-eval-v1` | 12.3 |
| `2026-11-28` | `develop_logs/notes/20261128_s6_16dev_actor_projection.md` | S6：16 Dev 的 v3 冻结与全帧投影 | `git:codex/benchmark-8baselines-eval-v1` | 7.3 |
| `2026-11-28` | `develop_logs/notes/20261128_s6_outlier_forensics.md` | S6 异常只读归因：先修连续段边界，保留 v3 几何 | `git:codex/benchmark-8baselines-eval-v1` | 15.6 |
| `2026-11-28` | `develop_logs/notes/20261128_s6_v3_1_continuity_refresh.md` | S6 v3.1：冻结几何上的纯源连续性刷新 | `git:codex/benchmark-8baselines-eval-v1` | 15.0 |
| `2026-11-28` | `develop_logs/notes/20261128_s6_v3_2_root_break_refresh.md` | S6 v3.2：仅收窄浮基／整人源断口 | `git:codex/benchmark-8baselines-eval-v1` | 11.8 |
| `2026-11-28` | `develop_logs/notes/20261128_s6_v3_3_blackout_break_refresh.md` | S6 v3.3：整人全遮挡断口刷新 | `git:codex/benchmark-8baselines-eval-v1` | 13.3 |
| `2026-11-29` | `develop_logs/notes/20261129_ab_branch_merge_unified.md` | 双分支无损合流与统一活态看板 | `git:codex/benchmark-8baselines-eval-v1` | 4.2 |
| `2026-11-29` | `develop_logs/notes/20261129_s7_k2_core_8baseline_ablation.md` | S7：固定演员 8 格式消融与显式双通道入口 | `git:codex/benchmark-8baselines-eval-v1` | 12.9 |
| `2026-11-29` | `develop_logs/notes/20261129_s7_v2_k2_core_fix.md` | S7-v2：三处工程修复与配对复核 | `git:codex/benchmark-8baselines-eval-v1` | 14.8 |
| `2026-11-29` | `develop_logs/notes/20261129_s8_core1_han_force_audit_and_closure.md` | S8-Core.1 / X3：Han 力数据审计、M_X 与原生闭合 | `git:codex/benchmark-8baselines-eval-v1` | 19.3 |
| `2026-11-29` | `develop_logs/notes/20261129_s8_core2a_han_xpred_and_propagation.md` | S8-Core.2a / X4.1：闭合算子 v2、Han X_pred 与缺陷分辨力 | `git:codex/benchmark-8baselines-eval-v1` | 28.4 |
| `2026-11-29` | `develop_logs/notes/20261129_s8_core2a_v2_han_xpred_and_propagation.md` | S8-Core.2a-v2：需求预滤波、小先验与冻结需求传播 | `git:codex/benchmark-8baselines-eval-v1` | 23.0 |
| `2026-11-29` | `develop_logs/notes/20261129_s8_prep_han_kxdev_and_k2_stress.md` | S8-Prep：Han 四人目标冻结；泛化压测在转换门禁停止 | `git:codex/benchmark-8baselines-eval-v1` | 10.7 |
| `2026-11-29` | `develop_logs/notes/20261129_s8_prep_part2_han_k2_stress.md` | S8-Prep Part 2：Han 肩带名称适配与零调参泛化压测 | `git:codex/benchmark-8baselines-eval-v1` | 13.2 |
| `2026-11-30` | `develop_logs/notes/20261130_kx1_full_chain_freeze_and_dashboard.md` | KX1：全链冻结、KX2 待签发协议与统一看板 | `git:codex/benchmark-8baselines-eval-v1` | 9.8 |
| `2026-11-30` | `develop_logs/notes/20261130_kx2a_k_heldout_blind.md` | KX2-A：9 位 K Held-Out 单次盲测 | `git:codex/benchmark-8baselines-eval-v1` | 16.4 |
| `2026-11-30` | `develop_logs/notes/20261130_kx2b_han_kxtest_blind.md` | KX2-B：Han KX-test 单次端到端盲测 | `git:codex/benchmark-8baselines-eval-v1` | 26.5 |
| `2026-11-30` | `develop_logs/notes/20261130_s8_core2a_v3_interior_cone_cv.md` | S8-Core.2a-v3：内接偏置锥与官方/诊断 CV | `git:codex/benchmark-8baselines-eval-v1` | 23.7 |
| `2026-11-30` | `develop_logs/notes/20261130_s8_core2b_opencap_confirmation.md` | S8-Core.2b / X4.2：OpenCap 冻结后跨实验室确认 | `git:codex/benchmark-8baselines-eval-v1` | 19.0 |
| `2026-11-30` | `develop_logs/notes/20261130_s9_load_gc_orthoload.md` | S9-Load / X5：GC 膝接触力与 OrthoLoad 椎体负荷审计 | `git:codex/benchmark-8baselines-eval-v1` | 35.2 |

## Phase 3 · 2026-12-01~05 KineLoad v0.1 冻结、476 肌全链与 Grouvel LAAS 外部盲测 (11 份)

| 日期 | 路径 | 标题 | 来源 | KB |
| :--- | :--- | :--- | :--- | :---: |
| `2026-12-01` | `develop_logs/notes/20261201_x_joint_noise_floor_confidence.md` | X 层联合残余本底、误差拆解与最小可分辨阈值（MDD）统计分析 | `git:codex/benchmark-8baselines-eval-v1` | 17.2 |
| `2026-12-01` | `develop_logs/notes/20261201_x_tipping_injection_dev.md` | X-Tip：Han KX-dev 物理缺陷增强实验 | `git:codex/benchmark-8baselines-eval-v1` | 39.8 |
| `2026-12-01` | `develop_logs/notes/20261201_x_tipping_v2_rigid_dev.md` | X-Tip v2 诊断交付：整身刚体倾倒与全窗动力学复核 | `git:codex/benchmark-8baselines-eval-v1` | 27.1 |
| `2026-12-02` | `develop_logs/notes/20261202_m1_opencap_dev_pilot.md` | M1 阶段（下肢 80 肌 `Rajagopal2023`）：OpenCap 受试者切分冻结与 Dev 诊断 Pilot 报告（STOP GATE 2） | `git:codex/benchmark-8baselines-eval-v1` | 26.2 |
| `2026-12-02` | `develop_logs/notes/20261202_m1_opencap_heldout_validation.md` | M1 阶段（下肢 80 肌 `Rajagopal2023`）：OpenCap M1 内部受试者留出验证报告（Within-OpenCap Subject Held-out for M1/EMG） | `git:codex/benchmark-8baselines-eval-v1` | 27.0 |
| `2026-12-02` | `develop_logs/notes/20261202_m2_m3_dev_pilot.md` | MorionGen M2（腰椎 324 肌 `FBLSmodel`）+ M3（颈部 72 肌 `HYOID`）Phase 2 Dev 诊断与冻结提案报告（STOP GATE 2） | `git:codex/benchmark-8baselines-eval-v1` | 36.5 |
| `2026-12-02` | `develop_logs/notes/20261202_m2_m3_heldout_validation.md` | MorionGen M2（腰椎 324 肌 `FBLSmodel`）+ M3（颈部 72 肌 `HYOID`）Phase 3 内部受试者留出集零调参验证报告 | `git:codex/benchmark-8baselines-eval-v1` | 38.8 |
| `2026-12-03` | `develop_logs/notes/20261203_m2_protocol_d_v2_j_recheck.md` | M2 (`FBLSmodel` 324 肌腰椎评估) × Protocol D v2 外力 `J` 单列置换复核报告 | `git:codex/benchmark-8baselines-eval-v1` | 24.8 |
| `2026-12-04` | `develop_logs/notes/20261204_external_blind_grouvel_laas.md` | Grouvel and LAAS external downstream validation | `git:codex/benchmark-8baselines-eval-v1` | 43.7 |
| `2026-12-05` | `develop_logs/notes/20261205_external_blind_grouvel_modelfoot_xm.md` | Grouvel 2023 forceplate transfer with a model-foot contact envelope | `git:codex/benchmark-8baselines-eval-v1` | 10.1 |
| `2026-12-05` | `develop_logs/notes/20261205_external_blind_grouvel_modelfoot_xm_v2.md` | Erratum · Grouvel model-foot forceplate and lumbar transfer | `git:codex/benchmark-8baselines-eval-v1` | 8.4 |

## Phase 4 · 2026-12-06~08 八基线 KineLoad v2 全量评测、Kimodo/ARDY 消融与 C2_prefix 因果闭环 (1 份)

| 日期 | 路径 | 标题 | 来源 | KB |
| :--- | :--- | :--- | :--- | :---: |
| `2026-12-08` | `develop_logs/notes/20261208_eight_baselines_v2_kimodo_ardy_c2_complete.md` | 2026-12-08 · 8 基线 KineLoad v2 全量评测、Kimodo/ARDY 内部消融与 ARDY C2_prefix 因果闭环总记录 | `session:20261208` | 4.2 |

## Phase 0 · 架构文档与无日期说明（docs / packages / reports） (37 份)

| 日期 | 路径 | 标题 | 来源 | KB |
| :--- | :--- | :--- | :--- | :---: |
| `undated` | `develop_logs/notes/20261117_degradation/README.md` | 八种格式退化对齐：开发核查 | `git:codex/benchmark-8baselines-eval-v1` | 8.0 |
| `undated` | `develop_logs/notes/20261117_degradation/fixed_template/README.md` | 八种格式退化对齐：开发核查 | `git:codex/benchmark-8baselines-eval-v1` | 3.6 |
| `undated` | `develop_logs/notes/20261117_degradation/source_v2/README.md` | 八种格式退化对齐：开发核查 | `git:codex/benchmark-8baselines-eval-v1` | 3.7 |
| `undated` | `develop_logs/notes/20261117_degradation/source_v3/README.md` | 八种格式退化对齐：开发核查 | `git:codex/benchmark-8baselines-eval-v1` | 3.7 |
| `undated` | `develop_logs/notes/20261117_k_rollback/README.md` | K3–K3.9 撤回与清理记录 | `git:codex/benchmark-8baselines-eval-v1` | 2.7 |
| `undated` | `develop_logs/notes/20261124_x_failure_attribution_v347/FAILURE_ATTRIBUTION.md` | X 失败归因：参考链、接触条件与方法选择 | `wd:untracked` | 16.1 |
| `undated` | `develop_logs/notes/20261124_x_failure_attribution_v347/METHOD_SUMMARY.md` | X 方法总结：从固定运动与接触估计外力 | `wd:untracked` | 9.5 |
| `undated` | `develop_logs/notes/20261124_x_failure_attribution_v347/REPRODUCE.md` | v347 证据回读与复算 | `wd:untracked` | 5.2 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/AGENTS.md` | Data App Authoring Guide | `wd:untracked` | 11.1 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/README.md` | Data app components | `wd:untracked` | 3.0 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/async-data.md` | Async data | `wd:untracked` | 3.8 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/bar-presentations.md` | Bar presentations | `wd:untracked` | 3.3 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/charts.md` | Charts | `wd:untracked` | 10.8 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/comparison-formatting.md` | Comparison formatting | `wd:untracked` | 2.7 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/controls.md` | Controls | `wd:untracked` | 4.6 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/filtering.md` | Filtering and exploration | `wd:untracked` | 9.0 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/funnels.md` | Funnels | `wd:untracked` | 1.4 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/layout.md` | Cards and layout | `wd:untracked` | 6.0 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/reports.md` | Report bindings | `wd:untracked` | 4.3 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/sortable-layout.md` | Sortable layout | `wd:untracked` | 8.8 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/sources.md` | Sources | `wd:untracked` | 1.9 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/docs/components/tables.md` | Tables | `wd:untracked` | 2.1 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/src/content/assets/README.md` | Authored content assets | `wd:untracked` | 0.2 |
| `undated` | `develop_logs/notes/motiongen_survey_revision/src/content/shared/README.md` | Shared authored content | `wd:untracked` | 0.2 |
| `undated` | `develop_logs/notes/physhoi_lab_replay_refactor_report.md` | PhysHOI Lab replay 工程整理报告 | `wd:untracked` | 1.6 |
| `undated` | `develop_logs/notes/physhoi_lab_toss_migration_report.md` | PhysHOI Toss → Isaac Lab 迁移验收报告 | `wd:untracked` | 0.6 |
| `undated` | `develop_logs/notes/physhoi_lab_training_experiment_report.md` | PhysHOI Lab 小规模训练实验报告 | `wd:untracked` | 1.6 |
| `undated` | `docs/validation/protocol_d_v2/README.md` | README | `git:codex/benchmark-8baselines-eval-v1` | 0.8 |
| `undated` | `docs/validation/protocol_d_v2/phase2_resume.md` | Phase 2 complete — await final human review | `git:codex/benchmark-8baselines-eval-v1` | 4.2 |
| `undated` | `docs/validation/protocol_d_v2/phase2_reverification.md` | Phase 2: Post-bugfix Zero-tuning Regression Re-verification | `git:codex/benchmark-8baselines-eval-v1` | 8.4 |
| `undated` | `packages/kineload/DEMO_RESULT.md` | kineload v1 固定 Dev Demo 交付记录 | `git:codex/benchmark-8baselines-eval-v1` | 12.6 |
| `undated` | `packages/kineload/EDGE_TRIM_DEMO_RESULT.md` | X 边界裁剪修复与 demo_dev_005 验收 | `git:codex/benchmark-8baselines-eval-v1` | 3.0 |
| `undated` | `packages/kineload/README.md` | kineload v1 | `git:codex/benchmark-8baselines-eval-v1` | 12.7 |
| `undated` | `reports_20261208/README_ARDY_C0_C1_C2_3ARM_ANALYSIS.md` | ARDY 3-Arm Causal Ablation (`C0_nocorr` vs `C1_corr` vs `C2_prefix`) | `backup:20261208` | 4.1 |
| `undated` | `reports_20261208/README_KIMODO_ARDY_ABLATION_V2.md` | KineLoad v2 · Kimodo & ARDY Internal Ablation Backup (`20261207_kimodo_ardy_ablation_v2`) | `backup:20261208` | 3.2 |
| `undated` | `reports_20261208/README_SIX_METHODS_V2_BACKUP.md` | KineLoad v2 · Six-Baseline Full Evaluation Backup (`20261206_six_methods_v2`) | `backup:20261207` | 2.4 |
| `undated` | `utils/motion_retarget/README.md` | Motion retarget pipeline | `git:codex/benchmark-8baselines-eval-v1` | 6.3 |
