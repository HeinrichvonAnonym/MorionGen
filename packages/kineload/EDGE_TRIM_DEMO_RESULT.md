# X 边界裁剪修复与 demo_dev_005 验收

执行代码提交：`3db50e33`，分支 `codex/kineload-v1`。
正式运行目录：`/home/heinrich/MorionGen-kineload-runs/demo_dev_005`。
固定动作仍为 `han/s001 s001_20220513_walk_1`，1,078 帧、69.86 kg；
使用相同三个标定动作重新执行 Protocol D v2 与完整 K → X → M1/M2/M3。

## 修复范围

仅修正 kineload 兼容层计分掩码，不修改冻结求解器、科学门或原始 X 数值。
XSpec 显式记录 `edge_trim_seconds=0.20`。输入已有上游 `eligible` 时保留该窗，
并与有效数值支持相交；否则在每个连续有效段首尾各排除 `round(0.20 * fps)` 帧。
账本记录配置及实际裁剪策略，聚合指纹包含此计分策略。

本次 250 Hz X 网格首尾各排除 50 帧，`total_frames=1078`、`eligible_frames=978`。
原始 X 数组保留用于追溯；M1/M2 实际 OpenSim 外力文件均经冻结
`boundary_hold_fill_250hz` 填充，填充边缘不参与计分。
M1 实际计分 196 个 50 Hz 帧，M2 为 40 个 10 Hz 帧；均处于 12.84–16.74 秒。

## 实测结果

| 指标 | demo_dev_004 | demo_dev_005 |
|---|---:|---:|
| M1 科学门 | 未通过 | 通过 |
| M2 科学门 | 通过 | 通过 |
| M3 科学门 | 通过 | 通过 |
| M1 DOF10 reserve / ID | 0.336187057 | 0.008943895 |
| M1 DOF10 reserve peak（Nm） | 577.981443 | 6.016191 |
| M2 pelvis residual force RMS（BW） | 0.502874701 | 0.017346796 |
| X 外力闭合残差 RMS（BW） | 0.430851722 | 0.003208540 |

有效窗内需求力最大值为 **1.383153337 BW**。
M2 残余实测为 0.017346796 BW；未将结果调整至预估的 0.1–0.2 BW。
三模块均 `status=ok`，双口径聚合的适用分母各为 1、过门数各为 1。
X_Tip 的冻结分类阈值可用性与此前相同，本次修复没有新增阈值或改变评分规则。

## 验证与资源

- **74 项 pytest 测试通过**；新增边界裁剪、不同采样率、上游窗、断点、短序列、账本和冻结填充测试。
- 除 `eligible` 及其关联的 `outside` 诊断掩码外，新旧 X 数值数组完全一致；M_K、M_X、全部 K 数组字节一致。
- M3 指标完全一致。新旧运行的差异核验全部通过。
- 重新校验 198 项记录资产；交付清单包含 136 项运行产物哈希。
- 总耗时 **446.673587 秒**；整个 cgroup 峰值内存 **412,311,552 bytes**。
- swap、OOM、封存路径访问、运行目录外原生写入均为 **0**。
- `demo_dev_004` 的 135 项已登记产物哈希仍匹配；冻结代码与暂停现场保持原样。

关键产物（均位于正式运行目录）：`run_config.json`、`run_ledger.json`、`summary.md`、
`aggregate.json`、`access_audit.json`、`edge_trim_verification.json`、`delivery_verification.json`。
复核工具：`examples/verify_edge_trim_demo.py` 与 `examples/verify_demo.py`。

修复版 wheel：`/home/heinrich/MorionGen-kineload-runs/dist/edge_trim_fix/kineload-0.1.0-py3-none-any.whl`；
构建与隔离安装检查通过，SHA-256 为
`8856401770b13ae31dab70e3eddbad6dec4b9ad5cb9a21e823fa4a624828bde5`。
