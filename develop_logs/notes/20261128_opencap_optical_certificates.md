# OpenCap 光学：14 段固定树全量实测与 scoped A 证书

按已批准的源处置和缺头／缺手固定树，完成 7 位保留演员、118 条、58,539 帧的标定后全量 IK、原生 OSIM 回读及公共公式核验。**统一双口径门禁：5/7 PASS、2/7 FAIL**。subject10, subject3, subject4, subject5, subject9 获得限定范围证书；subject11, subject2 保留 FAIL 评估单、未发通过证书。

subject2 的 RMS 及非标定集 P95 超限；subject11 的 RMS、P95 和收敛率超限。五位 PASS 证明的是已声明保留范围内的表面跟踪与可用公共公式绑定。没有提高迭代预算、改门槛或按残差删动作。

原始 **10 人／170 条／86,582 帧**永久保留在处置账本中。按审批将 subject6、subject7、subject8 共 51 条作演员级源除名，subject4/STSweakLegs1 作单条隔离；该条不是原标定。剩余 118 条含七条 static、原 14 条标定及 104 条非标定。subject11 原首条 walking 实为 walking2，继续使用 walking2 + squats1。

**双口径结果。** 以下统计合并所有原始可靠建模点，并包含数值失败帧；未平均逐动作分位数。门槛保持 P50≤6、RMS≤10、P95≤20 mm，收敛率≥99.5%。

| 演员 | 全集／非标定条数 | 全集 P50 / RMS / P95（mm） | 非标定 P50 / RMS / P95（mm） | 收敛率 全／非 | 结果 |
|---|---:|---:|---:|---:|---|
| subject10 | 17／15 | 4.29 / 8.02 / 16.82 | 4.39 / 8.18 / 17.42 | 99.988%／99.986% | PASS |
| subject11 | 17／15 | 4.82 / 15.49 / 21.10 | 4.92 / 16.56 / 22.30 | 98.989%／98.792% | FAIL |
| subject2 | 17／15 | 5.03 / 11.56 / 18.68 | 5.25 / 12.19 / 20.13 | 99.986%／99.984% | FAIL |
| subject3 | 17／15 | 4.27 / 7.23 / 15.17 | 4.24 / 7.27 / 15.26 | 99.989%／99.987% | PASS |
| subject4 | 16／14 | 4.14 / 6.80 / 14.50 | 4.25 / 6.89 / 14.56 | 100.000%／100.000% | PASS |
| subject5 | 17／15 | 4.08 / 7.46 / 15.39 | 4.16 / 7.63 / 15.55 | 100.000%／100.000% | PASS |
| subject9 | 17／15 | 4.33 / 8.79 / 17.85 | 4.49 / 9.05 / 18.23 | 100.000%／100.000% | PASS |

**尾部与源风险。** 每个 P99>40 mm、单区域 P95>30 mm 的触发项均附只读逐动作／逐标记归因及原始同段点距；这些披露不改变门禁或名单。

| 演员 | 全集 P99（mm） | 全集超 30 mm P95 区域 | 两口径披露项数 |
|---|---:|---|---:|
| subject10 | 28.60 | Thorax 30.2 | 2 |
| subject11 | 102.83 | Pelvis 42.0；LThigh 112.6 | 6 |
| subject2 | 45.38 | Pelvis 34.0；LThigh 64.1 | 6 |
| subject3 | 23.77 | 无 | 0 |
| subject4 | 21.62 | 无 | 0 |
| subject5 | 26.20 | 无 | 0 |
| subject9 | 33.05 | Pelvis 37.3；Thorax 30.0 | 4 |

subject9/DJAsym2 的右大腿互换线索按批准名单继续保留，已明确写入该演员证书的源披露；subject11/squatsAsym1 候选也完整参与实测。**PASS 不证明每条源标签无异常**，也不授予所有动作全帧 ROM 合法性。残差附件仅给出集中位置，未证明唯一物理成因。

**标记与固定树。** 原始表头核验为 160 条 51 字段、10 条 static 55 字段。模型绑定 47 个动态表面点；四个提供方计算字段 `R_HJC/L_HJC/R_HJC_reg/L_HJC_reg` 不进入检测、标定、IK、评分或独立真值。static 独有 `r_mknee/r_mankle/L_mknee/L_mankle` 是真实表面字段，保留原记录；它们未在原两条动态标定中出现，故不冒充已标定附着点。未读取提供方 IK 作参考。

拓扑为骨盆→胸；胸→双肩带→上臂→前臂；骨盆→双大腿→小腿→足，共 14 段。保持原始 Y-up、重力 −Y；全部使用父坐标系固定关节偏移、ZXY 旋转、零耦合器和零 child_frame_offset。七份共享模型各自仅由原两条标定冻结，均达到预登记几何停止条件。

**缺失通道与公式。** 肩／肘末端锚点是同一前臂内腕部 radius/ulna 表面点的冻结局部中点，随原生前臂刚体变换；不新增身体、观测点或评分权重。模型没有 Head、Hand，也未伪装 PiG。**无头部点簇 → 头胸不可观测；无独立手部点簇 → 手／腕不可观测**，这三个通道明确记录为 unobservable，不输出替代角度。

公共肩、髋、膝、复合单足踝的八项批准绑定和 ROM 资产完全沿用原契约；肘仅报告。单点肩带不代表完整肩胛／锁骨框架。编号腿部点簇只定义表面框架，标定期间冻结一次轴约定；髋中心尺寸代理和轴向连接不具有独立解剖真值。近伸直时的球关节扭转继续按原公式记为未定义，不补数值，也不授独立距下或 MTP 资格。

**验证证据。** 每演员 60 个完整树已知状态／微扰探针涵盖双侧与每个球关节分量的 0.001° 扰动，最大公式误差 **1.71e-13°**；全 58,539 帧实际 OSIM 回读的最大原点／标记往返差 **1.46e-14 m**。两项均满足原精度界限。数值往返验证表达一致性，光学残差另由门禁独立判定。

逐记录核对 2,751,084 个原始可靠建模观测点的评分域、原时钟、同一冻结模型、120 步预算和 100 ms 因果初值；标定／IK／评分使用修复点数均为 0。0.5 秒标定网格仅作等动作权重优化，原标定完整帧仍进入全集验收。新增 10 项及既有 54 项回归全部通过。所有来源均已用于开发，不是盲验；不证明骨内精度、惯性或载荷。全局 `A_qualified=false / k2_0_allowed=false`。

**保全与提交边界。** Han 已先独立提交 `09e80de`，本阶段未修改其模型、轨迹、评估或既有核心实现；新端点适配器与公共数学导出为独立文件。架构目录仅追加五个条目，所有旧条目及统一验收契约不变。3,350 项旧冻结资产、主树全部文件／链接、master、plans 均复核不变；没有触碰看板、渲染器、handoff_contract 或任何 a_to_k 文件。

证据入口：[逐演员门禁汇总](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261128_opencap_optical_certificates/run_v1/summary.json)、[原始分母与批准处置](/home/heinrich/MorionGen-k5-actor-prior/config/evalkit_osim_alignment_v1/opencap_optical_disposition_v1.json)、[独立全记录审计](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261128_opencap_optical_certificates/run_v1/delivery_audit.json)、[旧资产及 Han 保全](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261128_opencap_optical_certificates/preservation_after.json)、[证书交付索引](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261128_opencap_optical_certificates/handoff.json)。证书仅覆盖五位 PASS 的批准保留动作、该冻结模型和可用公式；本次提交后停止，不启动 K/X/KX 或追加来源处置。
