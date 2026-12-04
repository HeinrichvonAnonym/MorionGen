# Han / OpenCap FAIL 只读归因审阅（2026-11-28）

本轮要区分“树/标记绑定需要修正”与“局部源对应异常或固定形状限制”。仅重读 `09e80de` / `ea58b3a` 的冻结残差、原始解码坐标与掩码，执行 **0 次 IK**，未改模型、门槛、标签、动作名单或证书。

**结论：Han 的失败包含两类不同问题，不能统一归为骨盆软组织上限，也不能靠去掉原布局候选解决。** 四个 `sho_ant/post` 占全体平方误差 18.40%，两个 `hip_grtr` 占 12.52%；上臂主要受当前固定附件形状不相容限制，骨盆则有明显的树约束/锚点/既有解选择的待解释余量。s002、s003 在保持当前附件的独立刚体解析下界中，整身 RMS 仍为 10.58、10.65 mm；只改变位姿或放松树约束不足以达到 10 mm。

**OpenCap 找到此前单次互换枚举会漏掉的双重对应：`L_thigh1↔L_thigh3` 且 `L_thigh2↔L_thigh4`，`L_knee` 不变。** subject2 的 `DJAsym4/DJAsym5/walkingTS1`（3/17＝17.65%）及 subject11 的 `squatsAsym1`（1/17＝5.88%）在全部完整帧、分别以两条原标定作参考时，都支持这一对应。subject11 证据强；subject2 的点簇近对称，距离改善较小，仍须区分编号问题、物理重贴方向变化及几何歧义。**本轮没有执行任何处置，也不把排列假设当作改标签授权。**

**范围与口径。** Han 完整分析 7 人 / 403 条 / 1,581,818 帧、95 点、149,244,216 个原始可靠观测；原始 415 条 / 1,625,112 帧及既有隔离、41 点 static 的登记完整保留。OpenCap 分析两位 FAIL 演员各 17 条，共 34 条 / 16,191 帧；原始 170 条 / 86,582 帧、上一里程碑 118 条保留记录与另外五位 PASS 均不变。残差统计使用原可靠掩码，源布局检查使用未修复的源有效点；修复点入标定/评分始终为 0。RMS/P50/P95/P99 按观测合池计算，不平均各动作分位数；SSE 指平方误差和。下表长度均为 mm。

**Han：谁贡献了误差。** 全体 RMS/P50/P95/P99＝12.95 / 6.35 / 26.56 / 44.96。按全员 SSE 贡献排序的前 20 如下；[完整 95 点及七人各自前 20](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/review_tables.md)、[逐人全部 95 点目录](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/run_v1/han)保留 RMS/P50/P95/P99、观测数和精确 SSE。


| 序 | 原标记 | RMS | P50 | P95 | P99 | 全体 SSE % |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | l_hip_grtr | 33.10 | 15.45 | 69.62 | 96.92 | 6.75 |
| 2 | r_hip_grtr | 30.79 | 17.06 | 63.80 | 100.69 | 5.77 |
| 3 | r_sho_post | 28.78 | 23.07 | 52.07 | 67.96 | 5.23 |
| 4 | r_sho_ant | 27.01 | 24.87 | 44.61 | 51.96 | 4.59 |
| 5 | l_sho_ant | 26.15 | 23.04 | 43.54 | 55.64 | 4.29 |
| 6 | l_sho_post | 26.07 | 21.76 | 45.80 | 55.07 | 4.29 |
| 7 | trunk_xyph | 22.15 | 14.64 | 40.07 | 78.22 | 3.05 |
| 8 | r_tricep | 19.65 | 17.85 | 31.27 | 34.51 | 2.43 |
| 9 | pelvis_l_asis | 19.76 | 8.80 | 44.22 | 66.30 | 2.43 |
| 10 | pelvis_sac | 19.33 | 9.84 | 46.36 | 70.92 | 2.33 |
| 11 | l_tricep | 19.19 | 17.07 | 30.21 | 35.06 | 2.32 |
| 12 | pelvis_r_asis | 18.76 | 9.19 | 43.28 | 64.86 | 2.19 |
| 13 | r_elb_lat | 18.27 | 14.20 | 32.74 | 41.15 | 2.10 |
| 14 | l_elb_lat | 17.39 | 14.03 | 29.54 | 37.13 | 1.91 |
| 15 | trunk_t12 | 16.90 | 11.99 | 31.83 | 45.94 | 1.80 |
| 16 | l_knee_med | 16.34 | 9.22 | 31.54 | 52.36 | 1.67 |
| 17 | pelvis_r_psis | 16.11 | 8.60 | 35.40 | 52.52 | 1.62 |
| 18 | pelvis_l_psis | 16.06 | 8.78 | 33.72 | 53.46 | 1.61 |
| 19 | r_elb_med | 15.88 | 12.57 | 27.52 | 34.66 | 1.58 |
| 20 | r_knee_med | 15.69 | 8.13 | 31.41 | 47.71 | 1.54 |

双侧上臂合计占 31.64% SSE，其中四个肩部表面点占上臂自身的 58.15%；四个肘点占全体 7.07%，bicep/tricep 占 6.17%，不能把上臂问题全部归于肘点。双大腿占 27.75%，其中 `hip_grtr` 占全体 12.52%；胸段占 9.16%。双手合计仅占 0.384%，其中两枚 `thmb` 仅占 0.138%，不是这次全员 FAIL 的主要来源；这不取消拇指非刚性风险或证明手部旋转可观测。

来源材料将 `sho_ant/post` 描述为肱骨头前/后侧，体段列为 UpperArm；本轮只能证明其固定附着假设不适配部分运动，不能直接认定它们跨关节、应移入胸段或肩带。肘上髁的材料体段栏与解剖说明仍有歧义，需继续审阅，不能据残差静默改绑定。
[原来源语义附表](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/design_appendix/marker_source_semantics.md)。

**Han：骨盆九点的具体份额。** 双 ASIS 与 sac 合计贡献骨盆 SSE 的约 47.1%；误差并非只落在 `pelvis_l/r`。


| 骨盆原标记 | RMS | P95 | 全体 SSE % | 骨盆内 SSE % |
| --- | --- | --- | --- | --- |
| pelvis_l_asis | 19.76 | 44.22 | 2.43 | 16.47 |
| pelvis_sac | 19.33 | 46.36 | 2.33 | 15.77 |
| pelvis_r_asis | 18.76 | 43.28 | 2.19 | 14.83 |
| pelvis_r_psis | 16.11 | 35.40 | 1.62 | 10.97 |
| pelvis_l_psis | 16.06 | 33.72 | 1.61 | 10.90 |
| pelvis_l | 15.03 | 32.47 | 1.41 | 9.54 |
| pelvis_r | 13.94 | 30.48 | 1.20 | 8.14 |
| pelvis_r_ilcr | 12.88 | 23.32 | 1.02 | 6.93 |
| pelvis_l_ilcr | 12.40 | 22.99 | 0.95 | 6.45 |

骨盆点距的可靠观测平方差（相对冻结模型距离）中，动作内变化 / 动作间均值变化 / 恒定模型偏差分别占 **42.39% / 47.53% / 10.09%**；上臂对应为 **38.61% / 40.29% / 21.10%**。这是点距平方差分解，不能当作坐标残差 SSE 的因果分解，也不能把动作间均值变化直接认作重贴——不同姿势的软组织形变同样改变动作均值。

七人骨盆同段点对的最大跨动作中位距跨度为 27.9–54.6 mm；上臂为 65.7–122.8 mm，大腿为 72.2–152.8 mm，后者最大跨度点对均涉及 `hip_grtr`。s001/chair_1 的 `pelvis_r–pelvis_l_psis`：两条原标定中位距 238.65 / 236.69，本动作 211.38，动作内偏差 P95 25.28。其 `l_sho_ant–l_elb_lat` 还在同一条记录内从约 289 降至约 240，再回到约 287，支持姿势相关的非刚性/绑定不相容，不能由单一固定点距偏移完整解释。
[源点距时序图](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/run_v1/figures/han_s001_s001_20220513_chair_1_LUpperArm.png)；[全部点对逐动作对照](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/run_v1/han_all_pair_contrasts.csv)；[逐点对跨动作与动作内分解](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/run_v1/all_pair_profiles.json.gz)。

**Han：标定、候选与最差动作。** 14 条原标定均已单列整身及 Pelvis / 左右 UpperArm / Thorax / 左右 Thigh 的 RMS、P95；原选择保持不变。标定合池整身 RMS/P95＝8.13 / 16.32，但动态标定已暴露上臂问题：jumpingjack 的单侧上臂 P95 达 24.4–34.0，s004/squat_1 为 30.4 / 31.4，s007/squat_1 为 31.5 / 35.5；后者整身已为 10.43 / 21.61。因此问题并非只在非标定动作才出现。
[14 条全区域标定表](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/run_v1/han_calibration_metrics.csv)及[可读附表](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/review_tables.md)。

9f32ed2 的 66 条源布局候选中，4 条已由既有批准处置隔离；当前是 **62/403 条**，占帧数 21.43%、可靠观测 21.40%，贡献 **34.36% SSE**。其余未标记的 341 条仍贡献 **65.64% SSE**，RMS/P95＝**11.84 / 24.41**；其中非标定 327 条为 11.91 / 24.54。未标记不是“已证明干净”，但已能排除“只处置这批候选即可解释全员失败”的说法。原候选分母仍披露为 66/408（或原始 66/415），本轮不从残差增减候选或处置名单。

每人整身 RMS 最差 5 条如下；原名、各区域指标及每段源点距/两条标定中位距/动作内偏差在外挂附表完整展开。排序不是采集顺序。


| 演员 | 最差五条：动作（整身 RMS） |
| --- | --- |
| s001 | chair_1（22.81）；chair_2（22.33）；chair_3（21.88）；dog_1（19.87）；ballethighleg_1（19.79） |
| s002 | chair_1（19.60）；chair_3（18.88）；chair_4（18.61）；sidestretch_4（16.23）；squat_3（16.17） |
| s003 | chair_2（19.60）；chair_4（19.32）；chair_1（19.10）；dog_1（18.63）；chair_3（18.60） |
| s004 | dog_3（18.40）；dog_1（18.08）；ballethighleg_3（16.67）；ballethighleg_2（16.01）；ballethighleg_1（15.87） |
| s005 | dog_2（21.27）；dog_1（20.11）；dog_3（19.75）；chair_2（19.31）；chair_3（18.43） |
| s006 | chair_5（18.75）；sidestretch_1（18.13）；chair_2（17.66）；chair_3（17.59）；dog_3（16.74） |
| s007 | chair_1（15.23）；chair_2（15.12）；chair_3（14.71）；ballet_high_leg_2（11.80）；ballet_high_leg_4（11.46） |

源对应补查覆盖所有仍保留的历史候选段，加上最差五条及两条标定的六个主要段，共 339 个“动作×段”。原对应在 334 个中最好；另 5 个单次互换只改善约 0.10–1.90 mm，逐帧胜率约 58%–78%，没有 OpenCap 那种全帧一致、明显改善的模式。80 项与旧补查证据逐值复现。这不排除 Han 多标签同时互换、未检查段或真实重贴，现有证据不足以新增源隔离。
[全部假设与胜率](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/han_correspondence_review/summary.csv)。

**Han：固定形状与树约束的区分。** 在不求解 IK、不生成旋转/平移/位姿的前提下，额外用中心化交叉协方差的奇异值计算“每帧各体段独立运动、保持原局部附件”的最小 SSE 标量。它是当前冻结附件的解析下界，不是可行固定树解，也不是任意改模型后的物理极限。计算保留 proper rotation 条件，不允许镜像。

双侧上臂即使独立运动，仍保留原上臂 SSE 的 **75.9%–87.2%**：当前形状、标记绑定及标定代表性应优先审阅，单纯放松父子树不能消除主要误差。骨盆恰好不同：原骨盆 SSE 有 **57.0%–88.9%** 高于独立刚体下界；“九点自身不可刚性解释”不足以解释全部骨盆残差，需核查髋/躯干锚点、固定关节偏移与相邻大腿不相容如何牵动骨盆。这个余量也包含既有解的选择，不能唯一归因于树错误。所有 Han 未收敛帧仅贡献 0.00492% 总 SSE；增加迭代预算不是当前证据支持的主方向，但收敛不证明全局最优。


| 演员 | 原整身 RMS | 独立刚体下界 RMS | 候选 SSE % | 下一步候选工作（待审批） |
| --- | --- | --- | --- | --- |
| s001 | 14.20 | 9.95 | 27.30 | 先查骨盆—髋锚点/大腿牵动；并审阅肩部与 hip_grtr 附着 |
| s002 | 13.36 | 10.58 | 37.97 | 当前附件下界已超 10；优先上臂/髋部绑定与标定形状，树调整不能单独达标 |
| s003 | 14.25 | 10.65 | 48.14 | 当前附件下界已超 10；先审阅双上臂/大腿形状，再查骨盆约束 |
| s004 | 10.98 | 8.53 | 19.84 | 优先上臂固定形状及胸段约束；已保留 squat_3 的弱单交换线索，不据此隔离 |
| s005 | 12.68 | 9.23 | 30.99 | 先审阅双上臂形状，再查骨盆/胸段耦合残差 |
| s006 | 12.25 | 8.44 | 31.29 | 骨盆原 RMS 18.40、独立下界 6.14，先查髋/躯干锚点；不动 41 点 static 登记 |
| s007 | 10.65 | 8.07 | 33.77 | 原 squat_1 已整身超限，先查动态标定形状与上臂/胸段绑定，不替换标定 |

[逐演员逐段下界、全部逐动作标量证据](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/shape_floor_review/summary.json)。五人下界低于 10 不证明固定树可达，更不证明 P95 可过 20；s002/s003 的结论仅限保持当前附件几何。

**Han：只读标记子集敏感性。** 以下仅从原冻结残差取列，未重跑 IK；它衡量误差集中度，不改变门槛，也不能签发新 PASS。去掉四个肩点与两个 hip_grtr 后仍为 11.12 / 22.49，说明少数高误差点很重要，但并不包办全部超限。去掉低误差拇指甚至会因分母变化而升高 RMS。


| 冻结残差读数 | 剩余点数 | RMS | P95 |
| --- | --- | --- | --- |
| 全部 95 点 | 95 | 12.95 | 26.56 |
| 暂不统计四个 sho_ant/post | 91 | 11.96 | 23.56 |
| 暂不统计肩四点＋两 hip_grtr | 89 | 11.12 | 22.49 |
| 再暂不统计两 thmb | 87 | 11.24 | 22.65 |
| 事后去全体排名前 10（诊断） | 85 | 10.50 | 21.29 |
| 事后去全体排名前 20（诊断） | 75 | 9.27 | 18.55 |

[全部演员、保留全集/非标定集双口径敏感性](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/run_v1/han_subset_sensitivity.csv)。

**OpenCap：逐动作定位与全排列。** 两位演员的全 34 条动作均逐条披露整身、LThigh、Pelvis 的 RMS/P95，见[可读附表](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/review_tables.md)和[完整 CSV](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/run_v1/opencap_all_motion_metrics.csv)。全排列遍历五点 5!＝120 种，包括膝点的所有可能对应；下列四条的最优排列恰好都保持膝点不动。表中点距 RMS 是每帧十个点距相对两条原标定中位距均值的 RMS，再取动作中位数，**不是坐标 IK RMS**。


| 演员/动作 | 帧 | 原→最优点距 RMS | LThigh RMS / P95 | 全身 SSE % | 左大腿 SSE % |
| --- | --- | --- | --- | --- | --- |
| subject2/DJAsym4 | 256 | 5.75 → 3.43 | 75.04 / 123.22 | 25.28 | 32.97 |
| subject2/DJAsym5 | 256 | 5.61 → 3.00 | 74.41 / 127.48 | 25.34 | 32.42 |
| subject2/walkingTS1 | 184 | 4.82 → 3.19 | 72.86 / 122.41 | 15.83 | 22.34 |
| subject11/squatsAsym1 | 1414 | 18.75 → 1.50 | 97.65 / 153.13 | 73.08 | 96.30 |

subject2 三条合计占其全身 SSE **66.45%**、左大腿 SSE **87.72%**；subject11 一条占 **73.08% / 96.30%**。其余 14 / 16 条在所有完整帧均以原对应胜出。subject2 两条 DJAsym 的所有帧已经收敛，walkingTS1 仅 1 帧未收敛；subject11/squatsAsym1 集中 91 个未收敛帧，但全动作 1,414 帧均支持同一双重对应。残差尖峰不能主要归结为所有动作普遍存在的软组织上限或纯迭代不足。

两条原标定之间的左大腿十对中位距差，组 RMS 为 subject2 **2.73**、subject11 **2.69**，最大差分别 **6.50 / 5.20**；两人的标定原对应都胜出，按既有冻结宽界构造的区间没有分离。分别以每条标定为参考，仍得到同样四条非原对应动作。因此未发现 subject8 式标定双布局冲突；这不等于证明标定完全无偏差。

subject11/squatsAsym1 的 `L_thigh4–L_knee` 中位距转到约 149（原标定约 113 / 108），`L_thigh2–L_knee` 同时转到约 112（原标定约 150 / 148）；完整双交换将总体点距成本从 18.75 降到 1.50，单次交换不能同时修复该模式。subject2 的四边形更接近对称，三个动作的改善只有约 1.6–2.6；虽为全帧、双标定一致，仍不能仅凭距离把物理点簇重贴/转向与编号互换唯一分开。两个交换组成偶排列，四点有向体积保持符号；“没有手性翻转”不能排除这种对应变化。10% 只用于动作占比，不用于点距幅度阈值。

**待审批的 OpenCap 选项：** subject11 优先审阅 `squatsAsym1` 单条源隔离（1/17＝5.88%，不是标定）；subject2 优先核查三条记录的原标注或采集证据，若确认其对应/附着布局异常，则按 3/17＝17.65% 的既有口径讨论演员级单附着光学 A 除名。证据不足时继续保持 FAIL 与未定原因，不自动除名、不改标签、不改标定。两者都不应先按“跨全动作不可避免的皮肤运动极限”结案。处置后的 IK 及门禁会怎样，本轮没有证明。

[全部 120 排列得分](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/run_v1/opencap_all_120_permutation_scores.csv)；[34 条 × 十点对的跨动作与动作内证据](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/run_v1/opencap_all_pair_contrasts.csv)；[误差集中图](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/run_v1/opencap_all34_motion_RMS.png)。

**验证了什么、排除了什么、仍未证明什么。** 已逐值复现冻结整身分布及 9f32ed2 的源点距中位数/动作内 P95；逐标记 SSE 与演员总账、候选与非候选分区、437 条记录的原掩码/帧数均吻合。逐帧核验两种下界均不超过原残差 SSE，聚合核验三角不等式下界不超过独立刚体标量下界。正常对应、已知多标签排列、不能由排列解释的形变、缺点与镜像控制通过；静态依赖及实际加载清单未导入 frozen_historical。报告中的解释排除了“Han 只靠清掉 60+ 候选或去掉拇指即可解决”“骨盆误差全部是九点自身形变”“OpenCap 仅是全动作共同噪声”这些充分解释；没有证明唯一生物学病因、任何替代绑定正确性、未来固定树可达性或新资格。

本轮沿用登记的 OpenSim 4.6 / Python 3.11.15 / NumPy / SciPy 与 CPU 单线程，无安装。源距离与标量下界对已批准的正交坐标换基不变；未改源 C3D/TRC，未重做原生 OSIM 回读或公式探针，其旧证据保全。本轮时序图只使用记录内原时钟；没有把文件名、创建时间或 ZIP 时间当作绝对采集顺序。

**保全与交付。** 执行前后 3,350 项旧冻结资产逐项哈希一致；基线所有 8,880 个既有受跟踪文件/链接、主树 406,966 个文件/链接均一致，master、plans、core、看板、a_to_k、模型、轨迹、证书和处置账本未变。`A_qualified=false / k2_0_allowed=false`；Han 0/7 PASS 与 OpenCap 5/7 PASS 状态保持原样。所有大表、JSON、图与证据共约 409 MiB，仅在外挂目录；Git 只新增两个分析脚本、本报告和小摘要，未加入 npz、osim、压缩大 JSON 或原始大表。

[保全复核](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/protection_after.json)；[独立交叉核验](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/delivery_crosschecks.json)；[完整外挂产物 SHA256 清单](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics/delivery_manifest.json)；[轻量摘要](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/notes/20261128_han_opencap_fail_forensics_summary.json)。

实现：[残差、源点距与全排列分析](/home/heinrich/MorionGen-k5-actor-prior/python/scripts/osim_han_opencap_fail_forensics.py)；[Han 单交换补查与标量下界](/home/heinrich/MorionGen-k5-actor-prior/python/scripts/osim_han_fail_correspondence_review.py)。命令依次为主脚本 `before`、`analyze --run run_v1`，补查脚本无参数、`--shape-bound`，主脚本 `after`；产物目录采用只新增模式，环境与各次实现快照保存在外挂目录。结论停在归因审阅；后续树/绑定实验及源处置均等待审批。
