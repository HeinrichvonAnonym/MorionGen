# Han KX-dev：冻结 K4 参数对齐 pilot

## 需求与实验设计

本轮严格绑定 protocol `/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/kx_han_k4_smoke_20261122/protocol.json` 与 manifest `/home/heinrich/MorionGen-k4-han-kx-smoke/config/kx_han_k4_smoke_20261122/sample_manifest.json`（SHA-256 `51899c88c75acc74533e014d550504bb0b21f3aa5517fc2b4766e9eb0451b6ab`），抽样 seed 为 `20261122`。登记 10 条 trial × 8 种冻结输入表示，共 80 路；受试者 trial 数 `{"s004": 1, "s001": 4, "s002": 4, "s006": 1}`。K4 使用冻结 commit `dfe82393261902b4b4003c6b0943ca146176d279` 和 D-only 候选选择，运行时不读取 R 或 Han 原生模型。

完成状态：80/80 路有明确回执；拟合状态 `{"completed": 80}`，报告状态 `{"completed": 80}`。严格八路齐全的 trial block 为 10/10；只有这部分进入 trial-first paired 汇总，失败路线仍保留在 80 路分母。八格式是同一 trial 的配对重复，不当作独立样本。

## 发现了什么

- R→D 的非 scaffold/marker-observed 端点时序误差（每端点先取时间 P95，再在端点间汇总）：n=10，中位 0.0488 cm，P90 0.0981 cm，P95 0.1162 cm；每条路线最差端点对应的 trial-first 汇总为 n=10，中位 0.5706 cm，P90 4.1507 cm，P95 4.3092 cm。静态 native 骨段长度中位误差只有 n=10，中位 0.000000 cm，P90 0.000000 cm，P95 0.000000 cm。
- 单路最差运输端点为 `H03_kimodo` 的 `head`（20220513_dog_2_segment_0，时间 P95 4.478 cm）；这说明只看骨长会漏掉格式时序运输损失。
- D→M_K 静态 native 骨段长度误差处于浮点精度（n=10，中位 0.000000 cm，P90 0.000000 cm，P95 0.000000 cm），端到端 R→M_K 同样如此（n=10，中位 0.000000 cm，P90 0.000000 cm，P95 0.000000 cm）。这是 K4 按 source geometry 缩放骨长的结果，不代表整段姿态或动力学参数无损。
- 对 DYNAMICS OSIM，trial-first 中位：joint-frame P95 2.28 cm、body COM P95 3.22 cm、惯量主值相对误差 P95 31.8%、中立全身 COM 1.72 cm；FK joint-response P95 为 0.366 mm。
- 对 KINEMATICS OSIM，对应中位为 joint-frame 2.22 cm、body COM 1.45 cm、惯量 32.4%、中立 COM 1.73 cm、FK joint-response 0.384 mm。DYNAMICS 相比 KINEMATICS 的质量差更大（2.31% vs 0.21%），符合 AddBiomechanics 动力学优化质量与 header 输入质量口径不同；它没有解释掉惯量和 joint-frame 的主要差异。
- 最差 DYNAMICS 惯量路线是 `H05_ardy`（20220520_worrier1_2_segment_1，P95 56.6%）；最差 joint-frame 路线是 `H06_ardy`（20220520_tree_1_segment_2，P95 3.45 cm）。
- 拓扑共有 body/joint/coordinate/muscle/constraint 为 22/22/39/80/2；原生与 K4 marker 命名交集为 0，所以 marker-local 和 FK-marker 指标明确为 n=0，而不是零误差。每路有 [26, 27] 个 coordinate 语义/默认值/范围差异；FK 在 39 个公共坐标中比较 23 个，另 16 个按预注册规则单列（{"dependent_coordinate": 2, "locked_coordinate": 8, "perturbation_out_of_range": 6}）。
- 非完成路线 0 路；最终成功但中间候选失败的路线 4 路。`anomaly_routes` 的 160 条是 80×2 份审计中预期可见的 topology/coordinate 差异账本，不应解释为 160 次数值失败；candidate 质量/惯量代数有效性失败为 0 路。

![R-D-MK 几何归因](/home/heinrich/MorionGen-k4-han-kx-smoke/develop_logs/notes/20261122_k4_han_parameter_alignment_smoke/geometry_attribution.png)

![OSIM 参数热图](/home/heinrich/MorionGen-k4-han-kx-smoke/develop_logs/notes/20261122_k4_han_parameter_alignment_smoke/parameter_heatmap.png)

![KINEMATICS OSIM 参数热图](/home/heinrich/MorionGen-k4-han-kx-smoke/develop_logs/notes/20261122_k4_han_parameter_alignment_smoke/parameter_heatmap_kinematics.png)

## 验证了什么

- 冻结 K4 可否在 Han hybrid 运输层上完成八格式 D-only 拟合，并为每路保留候选、失败、选择和最终 `model.osim`。
- 原生 DYNAMICS/KINEMATICS OSIM 与 K4 模型在 topology、coordinate semantics、joint frames、marker、gravity、质量比例、COM、惯量及 ±1°/±1 mm FK response 上的逐名参数差异。
- `R→D`、`D→M_K`、`R→M_K` 被分开保存，避免把格式模板损失全部归到 K4。

## 推翻或限制了什么

- 总质量使用 Han header 体重作为 K4 输入，因此总质量接近不能解释为 K4 预测能力。
- hybrid 的 spine/neck/collar 是运输 scaffold，不是 Han 原生解剖真值；这些节点未进入原生参数对齐分母。
- 任意 coordinate 范围扩展或惯性参数差异只描述冻结模型实际状态，不因运动学拟合完成而获得动力学资格。
- 原生与 K4 marker 命名没有交集，因此本轮不能用 marker-local 对齐支持“marker 参数一致”；可比较的是公共 body/joint/coordinate/muscle/constraint 和非 marker FK 响应。

## 不能证明什么

本轮没有运行原生动力学闭合、残余力、逆动力学、关节矩或 `M_KX_gold/M_KX_deploy`；也没有冻结正式参数阈值。因此结果不能宣称 KX 验收通过、K4 可用于受力分析，或 10 条样本代表 Han 总体。

逐路线 80 路账本、失败/异常、按方法 n/10、按受试者与 worst cases 见 `/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/kx_han_k4_smoke_20261122/route_metrics.json` 与 `/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/kx_han_k4_smoke_20261122/summary.json`。总质量绝对误差与有符号 bias 分开保存，不能互相替代。
