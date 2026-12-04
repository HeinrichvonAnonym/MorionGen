# S8-Core.2a-v3：内接偏置锥与官方/诊断 CV

基线 521a797d；仅 Han s001/s002/s004/s006。SHA 核验并只读复用 ce86a76b 的 209 条源 native 与 128 路 F_K native 数组；原生 ID、K2.0 重跑均为 0。固定面板 27 条/50,125 帧，包含 11 条 walk 和 4 条真实 balletsmalljump。

**官方五家族全部有限排名=False；官方优胜者=无。** 缓存非正竖直需求与金标承载同时出现于 6 条试次、18 个独立时间帧、26 个脚帧。按本轮全零安全规则，所有家族在这些帧的 COP 必然缺失；按原评分规则，官方 OOF 综合误差仍为无限。

**按用户后续明确决定：保持全部物理与评分规则，不签发 v3 候选、不运行赢家敏感性与传播。正需求子集仅为只读诊断，不替代官方排名。external_lock=true、force_eligible=false、X_qualified=false。**

## 数学实现与硬门禁

采用 w=w_base+CΔc，Δc≥0。每只活跃脚在全部支撑顶点的算术平均位置（Y=0）放置 Fmin=min(0.005×BW,max(0,0.25×F_req,y/n_active)) 的竖直力与世界原点力矩 p×F；无剪力、无自由矩。无活跃脚或 F_req,y≤0 时总输出严格全零。
相同 10 Hz 段内预滤波、小先验网格、τ₀=0.02 s、8 射线/legacy 4 射线、几何和观测支持均沿用 v2。所有目标对总输出计罚：RHS 减 O×w_base；legacy 原系数 L2 项同样对总 c_base+Δc 计罚，c_base 用固定均值坐标在原四射线凸包表示。输出不后滤波，不裁零，不补 COP。
原 s8_core2a_metrics.py 字节不变：TARGETS、score/rank_records、缺失 COP 无限惩罚及严格通过口径全部保留。新增 96 项测试覆盖 26 个静立组合（力 [0.985,1.015] BW、残余 <0.015 BW）、39 个无接触/非正需求全零组合、随机非负锥不变性、floor=0 对 v2 回归、总输出 RHS、动态可行平衡与缺口隔离。

27 条×13 配置及 physics 的全部完整输出约束门禁=True。下列每项对全部配置和试次取最大值；0.0000 是四位小数显示，数值容差固定 1e−9，原始值保存在摘要。

| 约束 | 全面板最大违规 |
|---|---:|
| normal_violation_N | 0.0000 |
| friction_violation_N | 0.0000 |
| cop_outside_max_m | 0.0000 |
| free_moment_bound_violation_Nm | 0.0000 |
| inactive_wrench_max | 0.0000 |

## 官方 COP 缺失与五家族排名

| 配置 | v2 缺失脚帧/记录 | v3 缺失脚帧/记录 | v3 完整 COP 记录 n |
|---|---:|---:|---:|
| legacy_0 | 1094/20 | 26/6 | 21 |
| minimum_contact_wrench_0.0001 | 962/22 | 26/6 | 21 |
| minimum_contact_wrench_0.001 | 769/22 | 26/6 | 21 |
| minimum_contact_wrench_0.01 | 328/20 | 26/6 | 21 |
| minimum_contact_wrench_temporal_0.0001 | 898/22 | 26/6 | 21 |
| minimum_contact_wrench_temporal_0.001 | 544/22 | 26/6 | 21 |
| minimum_contact_wrench_temporal_0.01 | 170/17 | 26/6 | 21 |
| minimum_joint_moment_0.0001 | 1023/22 | 26/6 | 21 |
| minimum_joint_moment_0.001 | 998/22 | 26/6 | 21 |
| minimum_joint_moment_0.01 | 881/22 | 26/6 | 21 |
| minimum_joint_moment_temporal_0.0001 | 1026/22 | 26/6 | 21 |
| minimum_joint_moment_temporal_0.001 | 697/22 | 26/6 | 21 |
| minimum_joint_moment_temporal_0.01 | 266/19 | 26/6 | 21 |

金标 Fn>0.05 BW 的脚帧总数 95411，其中光学未接触 0。正需求之外的安全门冲突与正需求内的剩余缺失分别留账，未删除官方记录或帧。

| 家族 | v2 官方 OOF 误差 | v3 官方 OOF 误差 | 最差动作失败率 |
|---|---:|---:|---:|
| legacy | N/A | N/A | 1.0000 |
| minimum_contact_wrench | N/A | N/A | 1.0000 |
| minimum_contact_wrench_temporal | N/A | N/A | 1.0000 |
| minimum_joint_moment | N/A | N/A | 1.0000 |
| minimum_joint_moment_temporal | N/A | N/A | 1.0000 |

表中官方 N/A 按原规则排序为 ∞，不是忽略缺失后重新平均；deterministic_rank_first 仅保存原结构顺序结果，不作为推荐候选。官方仍为三人训练选权重、留出一人评分。

| 官方留出演员 | legacy | contact | contact temporal | joint | joint temporal |
|---|---:|---:|---:|---:|---:|
| han/s001 | 0.0 | 0.0001 | 0.0001 | 0.0001 | 0.0001 |
| han/s002 | 0.0 | 0.0001 | 0.0001 | 0.0001 | 0.0001 |
| han/s004 | 0.0 | 0.0001 | 0.0001 | 0.0001 | 0.0001 |
| han/s006 | 0.0 | 0.0001 | 0.0001 | 0.0001 | 0.0001 |

## 非正需求冲突的精确分母与动作

| 试次 | 族 | 全部非正需求帧 | 冲突时间帧 | 冲突脚帧 | 其中光学活跃 |
|---|---|---:|---:|---:|---:|
| s001_20220513_balletsmalljump_2 | jump | 90 | 5 | 8 | 8 |
| s001_20220513_walk_1 | walk | 3 | 3 | 3 | 3 |
| s002_20220520_ballethighleg_2 | other | 3 | 3 | 3 | 3 |
| s002_20220520_balletsmalljump_1 | jump | 181 | 0 | 0 | 0 |
| s004_20220524_ballethighleg_1 | other | 5 | 5 | 10 | 10 |
| s004_20220524_balletsmalljump_1 | jump | 135 | 1 | 1 | 1 |
| s006_20220614_balletsmalljump_2 | jump | 43 | 1 | 1 | 1 |

| 动作族 | 非正需求帧 | 冲突时间帧 | 冲突脚帧 |
|---|---:|---:|---:|
| static | 0 | 0 | 0 |
| walk | 3 | 3 | 3 |
| squat | 0 | 0 | 0 |
| jump | 449 | 7 | 10 |
| other | 8 | 8 | 13 |

总计 460 个非正需求帧；冲突脚帧 26 中光学活跃 26。逐帧时间、左右脚、raw/10 Hz 需求及金标 Fn/BW 均见摘要 conflicts.examples。未由这些现象推断原传感器必错或惯性参数必错。

上述冲突之外尚未解释的缺失脚帧（逐配置）为 {'legacy_0': 0, 'minimum_contact_wrench_0.0001': 0, 'minimum_contact_wrench_0.001': 0, 'minimum_contact_wrench_0.01': 0, 'minimum_contact_wrench_temporal_0.0001': 0, 'minimum_contact_wrench_temporal_0.001': 0, 'minimum_contact_wrench_temporal_0.01': 0, 'minimum_joint_moment_0.0001': 0, 'minimum_joint_moment_0.001': 0, 'minimum_joint_moment_0.01': 0, 'minimum_joint_moment_temporal_0.0001': 0, 'minimum_joint_moment_temporal_0.001': 0, 'minimum_joint_moment_temporal_0.01': 0}。本轮各项均为 0：所有剩余缺失均由上述全零安全门冲突精确解释。

逻辑证据：required_y≤0 ⇒ 安全门强制预测总 wrench=0；同帧 gold Fn>0.05 BW ⇒ 原评分要求 COP；预测 Fn=0 ⇒ COP 未定义 ⇒ 整条记录综合误差 None/∞。每条 OOF 记录必出现一次，故任何这种冲突足以阻止该家族有限 OOF 排名。

## 只读诊断：required_lp10_y > 0 子集

诊断支持为 eligible AND required_lp10_y>0：保留 49665/50125 帧，排除全部 460 个非正需求帧（不只排除金标承载冲突帧）。27 条原记录仍保留，预测数值、原滤波与时序状态、事件定义和 score/rank_records 函数不改；只改变诊断评分掩码，QP 重跑 0。诊断输出与官方输出分文件存储。

| 家族 | 官方 OOF | 沿用官方折权重：诊断误差/名次 | 诊断内三人选权重：OOF 误差/名次 |
|---|---:|---:|---:|
| legacy | N/A | 3.1187/1 | 3.1187/1 |
| minimum_contact_wrench | N/A | 3.2348/2 | 3.2457/2 |
| minimum_contact_wrench_temporal | N/A | 3.2476/3 | 3.2476/3 |
| minimum_joint_moment | N/A | 3.3547/5 | 3.3547/5 |
| minimum_joint_moment_temporal | N/A | 3.2941/4 | 3.2941/4 |

误差均值按既有规则先在别名组聚合、再对组取均值；排名仍按最差动作失败率、综合误差、结构顺序。第二种诊断严格使用其余三人的正需求数据选权重，再评留出演员；不使用该演员选择折内权重。完整网格与两种诊断的分母均见摘要。它们是条件子集结果，不证明完整数据上的优胜者或可签发资格。

| 诊断子集留出演员 | legacy | contact | contact temporal | joint | joint temporal |
|---|---:|---:|---:|---:|---:|
| han/s001 | 0.0 | 0.0001 | 0.0001 | 0.0001 | 0.0001 |
| han/s002 | 0.0 | 0.001 | 0.0001 | 0.0001 | 0.0001 |
| han/s004 | 0.0 | 0.0001 | 0.0001 | 0.0001 | 0.0001 |
| han/s006 | 0.0 | 0.0001 | 0.0001 | 0.0001 | 0.0001 |

## 官方 13 配置、支撑与五动作族

| 配置 | 力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量/BW·时长 | 五指标有效 n | 严格通过/27 |
|---|---:|---:|---:|---:|---:|---|---:|
| legacy_0 | 0.2335 | 0.1030 | 0.0040 | 0.0757 | 0.0921 | 27/21/21/2/2 | 0 |
| minimum_contact_wrench_0.0001 | 0.2292 | 0.1141 | 0.0039 | 0.1169 | 0.1235 | 27/21/21/2/2 | 0 |
| minimum_contact_wrench_0.001 | 0.2319 | 0.1151 | 0.0039 | 0.1271 | 0.1391 | 27/21/21/2/2 | 0 |
| minimum_contact_wrench_0.01 | 0.2462 | 0.1133 | 0.0040 | 0.2095 | 0.2159 | 27/21/21/2/2 | 0 |
| minimum_contact_wrench_temporal_0.0001 | 0.2326 | 0.1076 | 0.0045 | 0.1155 | 0.1234 | 27/21/21/2/2 | 0 |
| minimum_contact_wrench_temporal_0.001 | 0.2326 | 0.1091 | 0.0049 | 0.1217 | 0.1389 | 27/21/21/2/2 | 0 |
| minimum_contact_wrench_temporal_0.01 | 0.2682 | 0.1115 | 0.0047 | 0.2082 | 0.2151 | 27/21/21/2/2 | 0 |
| minimum_joint_moment_0.0001 | 0.2223 | 0.0986 | 0.0063 | 0.0887 | 0.1012 | 27/21/21/2/2 | 0 |
| minimum_joint_moment_0.001 | 0.2226 | 0.0987 | 0.0064 | 0.0887 | 0.1012 | 27/21/21/2/2 | 0 |
| minimum_joint_moment_0.01 | 0.2222 | 0.0994 | 0.0064 | 0.0887 | 0.1013 | 27/21/21/2/2 | 0 |
| minimum_joint_moment_temporal_0.0001 | 0.2192 | 0.0938 | 0.0053 | 0.0851 | 0.0842 | 27/21/21/2/2 | 0 |
| minimum_joint_moment_temporal_0.001 | 0.2185 | 0.0942 | 0.0051 | 0.0860 | 0.0847 | 27/21/21/2/2 | 0 |
| minimum_joint_moment_temporal_0.01 | 0.2491 | 0.0968 | 0.0054 | 0.0912 | 0.0878 | 27/21/21/2/2 | 0 |

COP/自由矩的完整记录 n 要求所有应评分脚有定义，峰值/冲量要求两脚完整事件；只用于描述统计，不改变原 CV 得分。原 CV 对可用指标取归一化均值，缺失 COP/数值失败仍整条无限，有限排名不等于五指标全部完整或通过。

| 配置/支撑 | 帧 | 力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量 | 五指标有效 n |
|---|---:|---:|---:|---:|---:|---:|---|
| legacy_0/single | 2419 | 0.1295 | 0.0752 | 0.0106 | N/A | N/A | 12/10/10/0/0 |
| legacy_0/double | 46716 | 0.2691 | 0.0928 | 0.0038 | 0.0757 | 0.0921 | 27/23/23/2/2 |
| minimum_contact_wrench_0.0001/single | 2419 | 0.1527 | 0.0825 | 0.0059 | N/A | N/A | 12/10/10/0/0 |
| minimum_contact_wrench_0.0001/double | 46716 | 0.2569 | 0.1111 | 0.0039 | 0.1169 | 0.1235 | 27/23/23/2/2 |
| minimum_contact_wrench_0.001/single | 2419 | 0.1526 | 0.0825 | 0.0059 | N/A | N/A | 12/10/10/0/0 |
| minimum_contact_wrench_0.001/double | 46716 | 0.2563 | 0.1119 | 0.0039 | 0.1271 | 0.1391 | 27/23/23/2/2 |
| minimum_contact_wrench_0.01/single | 2419 | 0.1523 | 0.0825 | 0.0059 | N/A | N/A | 12/10/10/0/0 |
| minimum_contact_wrench_0.01/double | 46716 | 0.2714 | 0.1133 | 0.0040 | 0.2095 | 0.2159 | 27/23/23/2/2 |
| minimum_contact_wrench_temporal_0.0001/single | 2419 | 0.1527 | 0.0825 | 0.0059 | N/A | N/A | 12/10/10/0/0 |
| minimum_contact_wrench_temporal_0.0001/double | 46716 | 0.2418 | 0.1067 | 0.0045 | 0.1155 | 0.1234 | 27/23/23/2/2 |
| minimum_contact_wrench_temporal_0.001/single | 2419 | 0.1524 | 0.0824 | 0.0059 | N/A | N/A | 12/10/10/0/0 |
| minimum_contact_wrench_temporal_0.001/double | 46716 | 0.2417 | 0.1081 | 0.0049 | 0.1217 | 0.1389 | 27/23/23/2/2 |
| minimum_contact_wrench_temporal_0.01/single | 2419 | 0.1504 | 0.0813 | 0.0059 | N/A | N/A | 12/10/10/0/0 |
| minimum_contact_wrench_temporal_0.01/double | 46716 | 0.2787 | 0.1098 | 0.0047 | 0.2082 | 0.2151 | 27/23/23/2/2 |
| minimum_joint_moment_0.0001/single | 2419 | 0.1527 | 0.0825 | 0.0059 | N/A | N/A | 12/10/10/0/0 |
| minimum_joint_moment_0.0001/double | 46716 | 0.2725 | 0.0986 | 0.0061 | 0.0887 | 0.1012 | 27/23/23/2/2 |
| minimum_joint_moment_0.001/single | 2419 | 0.1527 | 0.0824 | 0.0059 | N/A | N/A | 12/10/10/0/0 |
| minimum_joint_moment_0.001/double | 46716 | 0.2729 | 0.0987 | 0.0062 | 0.0887 | 0.1012 | 27/23/23/2/2 |
| minimum_joint_moment_0.01/single | 2419 | 0.1526 | 0.0817 | 0.0058 | N/A | N/A | 12/10/10/0/0 |
| minimum_joint_moment_0.01/double | 46716 | 0.2724 | 0.0994 | 0.0064 | 0.0887 | 0.1013 | 27/23/23/2/2 |
| minimum_joint_moment_temporal_0.0001/single | 2419 | 0.1527 | 0.0825 | 0.0059 | N/A | N/A | 12/10/10/0/0 |
| minimum_joint_moment_temporal_0.0001/double | 46716 | 0.2340 | 0.0938 | 0.0051 | 0.0851 | 0.0842 | 27/23/23/2/2 |
| minimum_joint_moment_temporal_0.001/single | 2419 | 0.1525 | 0.0823 | 0.0059 | N/A | N/A | 12/10/10/0/0 |
| minimum_joint_moment_temporal_0.001/double | 46716 | 0.2307 | 0.0942 | 0.0051 | 0.0860 | 0.0847 | 27/23/23/2/2 |
| minimum_joint_moment_temporal_0.01/single | 2419 | 0.1506 | 0.0806 | 0.0059 | N/A | N/A | 12/10/10/0/0 |
| minimum_joint_moment_temporal_0.01/double | 46716 | 0.2704 | 0.0968 | 0.0052 | 0.0912 | 0.0878 | 27/23/23/2/2 |

| 配置/动作族 | 记录/帧 | 力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量 | 五指标有效 n |
|---|---:|---:|---:|---:|---:|---:|---|
| legacy_0/static | 4/16766 | 0.0944 | 0.0916 | 0.0013 | 0.0757 | 0.0921 | 4/4/4/2/2 |
| legacy_0/walk | 11/874 | 0.3512 | 0.1096 | 0.0050 | N/A | N/A | 11/10/10/0/0 |
| legacy_0/squat | 4/12378 | 0.0953 | 0.0494 | 0.0032 | N/A | N/A | 4/4/4/0/0 |
| legacy_0/jump | 4/7640 | 0.3193 | 0.0654 | 0.0040 | N/A | N/A | 4/1/1/0/0 |
| legacy_0/other | 4/12467 | 0.1866 | 0.0686 | 0.0129 | N/A | N/A | 4/2/2/0/0 |
| minimum_contact_wrench_0.0001/static | 4/16766 | 0.1292 | 0.1136 | 0.0018 | 0.1169 | 0.1235 | 4/4/4/2/2 |
| minimum_contact_wrench_0.0001/walk | 11/874 | 0.3757 | 0.1204 | 0.0056 | N/A | N/A | 11/10/10/0/0 |
| minimum_contact_wrench_0.0001/squat | 4/12378 | 0.0761 | 0.0581 | 0.0034 | N/A | N/A | 4/4/4/0/0 |
| minimum_contact_wrench_0.0001/jump | 4/7640 | 0.3054 | 0.1111 | 0.0059 | N/A | N/A | 4/1/1/0/0 |
| minimum_contact_wrench_0.0001/other | 4/12467 | 0.1886 | 0.0771 | 0.0030 | N/A | N/A | 4/2/2/0/0 |
| minimum_contact_wrench_0.001/static | 4/16766 | 0.1388 | 0.1140 | 0.0018 | 0.1271 | 0.1391 | 4/4/4/2/2 |
| minimum_contact_wrench_0.001/walk | 11/874 | 0.3718 | 0.1182 | 0.0059 | N/A | N/A | 11/10/10/0/0 |
| minimum_contact_wrench_0.001/squat | 4/12378 | 0.0759 | 0.0580 | 0.0034 | N/A | N/A | 4/4/4/0/0 |
| minimum_contact_wrench_0.001/jump | 4/7640 | 0.2944 | 0.1119 | 0.0060 | N/A | N/A | 4/1/1/0/0 |
| minimum_contact_wrench_0.001/other | 4/12467 | 0.1887 | 0.0770 | 0.0030 | N/A | N/A | 4/2/2/0/0 |
| minimum_contact_wrench_0.01/static | 4/16766 | 0.1939 | 0.1136 | 0.0016 | 0.2095 | 0.2159 | 4/4/4/2/2 |
| minimum_contact_wrench_0.01/walk | 11/874 | 0.3644 | 0.1217 | 0.0062 | N/A | N/A | 11/10/10/0/0 |
| minimum_contact_wrench_0.01/squat | 4/12378 | 0.0761 | 0.0571 | 0.0034 | N/A | N/A | 4/4/4/0/0 |
| minimum_contact_wrench_0.01/jump | 4/7640 | 0.2801 | 0.1116 | 0.0060 | N/A | N/A | 4/1/1/0/0 |
| minimum_contact_wrench_0.01/other | 4/12467 | 0.1910 | 0.0759 | 0.0031 | N/A | N/A | 4/2/2/0/0 |
| minimum_contact_wrench_temporal_0.0001/static | 4/16766 | 0.1242 | 0.1126 | 0.0018 | 0.1155 | 0.1234 | 4/4/4/2/2 |
| minimum_contact_wrench_temporal_0.0001/walk | 11/874 | 0.3903 | 0.1184 | 0.0058 | N/A | N/A | 11/10/10/0/0 |
| minimum_contact_wrench_temporal_0.0001/squat | 4/12378 | 0.0770 | 0.0587 | 0.0037 | N/A | N/A | 4/4/4/0/0 |
| minimum_contact_wrench_temporal_0.0001/jump | 4/7640 | 0.2882 | 0.1067 | 0.0075 | N/A | N/A | 4/1/1/0/0 |
| minimum_contact_wrench_temporal_0.0001/other | 4/12467 | 0.1862 | 0.0770 | 0.0038 | N/A | N/A | 4/2/2/0/0 |
| minimum_contact_wrench_temporal_0.001/static | 4/16766 | 0.1353 | 0.1139 | 0.0018 | 0.1217 | 0.1389 | 4/4/4/2/2 |
| minimum_contact_wrench_temporal_0.001/walk | 11/874 | 0.3786 | 0.1223 | 0.0057 | N/A | N/A | 11/10/10/0/0 |
| minimum_contact_wrench_temporal_0.001/squat | 4/12378 | 0.0758 | 0.0587 | 0.0037 | N/A | N/A | 4/4/4/0/0 |
| minimum_contact_wrench_temporal_0.001/jump | 4/7640 | 0.2708 | 0.1081 | 0.0064 | N/A | N/A | 4/1/1/0/0 |
| minimum_contact_wrench_temporal_0.001/other | 4/12467 | 0.1872 | 0.0764 | 0.0039 | N/A | N/A | 4/2/2/0/0 |
| minimum_contact_wrench_temporal_0.01/static | 4/16766 | 0.1944 | 0.1136 | 0.0018 | 0.2082 | 0.2151 | 4/4/4/2/2 |
| minimum_contact_wrench_temporal_0.01/walk | 11/874 | 0.3808 | 0.1243 | 0.0067 | N/A | N/A | 11/10/10/0/0 |
| minimum_contact_wrench_temporal_0.01/squat | 4/12378 | 0.0780 | 0.0577 | 0.0036 | N/A | N/A | 4/4/4/0/0 |
| minimum_contact_wrench_temporal_0.01/jump | 4/7640 | 0.2670 | 0.1098 | 0.0065 | N/A | N/A | 4/1/1/0/0 |
| minimum_contact_wrench_temporal_0.01/other | 4/12467 | 0.1946 | 0.0749 | 0.0039 | N/A | N/A | 4/2/2/0/0 |
| minimum_joint_moment_0.0001/static | 4/16766 | 0.1067 | 0.0563 | 0.0027 | 0.0887 | 0.1012 | 4/4/4/2/2 |
| minimum_joint_moment_0.0001/walk | 11/874 | 0.3592 | 0.1289 | 0.0065 | N/A | N/A | 11/10/10/0/0 |
| minimum_joint_moment_0.0001/squat | 4/12378 | 0.0698 | 0.0515 | 0.0039 | N/A | N/A | 4/4/4/0/0 |
| minimum_joint_moment_0.0001/jump | 4/7640 | 0.3309 | 0.0986 | 0.0082 | N/A | N/A | 4/1/1/0/0 |
| minimum_joint_moment_0.0001/other | 4/12467 | 0.1634 | 0.0716 | 0.0070 | N/A | N/A | 4/2/2/0/0 |
| minimum_joint_moment_0.001/static | 4/16766 | 0.1067 | 0.0563 | 0.0027 | 0.0887 | 0.1012 | 4/4/4/2/2 |
| minimum_joint_moment_0.001/walk | 11/874 | 0.3590 | 0.1283 | 0.0066 | N/A | N/A | 11/10/10/0/0 |
| minimum_joint_moment_0.001/squat | 4/12378 | 0.0698 | 0.0515 | 0.0039 | N/A | N/A | 4/4/4/0/0 |
| minimum_joint_moment_0.001/jump | 4/7640 | 0.3309 | 0.0987 | 0.0082 | N/A | N/A | 4/1/1/0/0 |
| minimum_joint_moment_0.001/other | 4/12467 | 0.1633 | 0.0715 | 0.0070 | N/A | N/A | 4/2/2/0/0 |
| minimum_joint_moment_0.01/static | 4/16766 | 0.1067 | 0.0562 | 0.0027 | 0.0887 | 0.1013 | 4/4/4/2/2 |
| minimum_joint_moment_0.01/walk | 11/874 | 0.3573 | 0.1250 | 0.0073 | N/A | N/A | 11/10/10/0/0 |
| minimum_joint_moment_0.01/squat | 4/12378 | 0.0694 | 0.0509 | 0.0039 | N/A | N/A | 4/4/4/0/0 |
| minimum_joint_moment_0.01/jump | 4/7640 | 0.3313 | 0.0994 | 0.0081 | N/A | N/A | 4/1/1/0/0 |
| minimum_joint_moment_0.01/other | 4/12467 | 0.1626 | 0.0712 | 0.0069 | N/A | N/A | 4/2/2/0/0 |
| minimum_joint_moment_temporal_0.0001/static | 4/16766 | 0.0945 | 0.0668 | 0.0026 | 0.0851 | 0.0842 | 4/4/4/2/2 |
| minimum_joint_moment_temporal_0.0001/walk | 11/874 | 0.3941 | 0.1286 | 0.0058 | N/A | N/A | 11/10/10/0/0 |
| minimum_joint_moment_temporal_0.0001/squat | 4/12378 | 0.0670 | 0.0549 | 0.0040 | N/A | N/A | 4/4/4/0/0 |
| minimum_joint_moment_temporal_0.0001/jump | 4/7640 | 0.2907 | 0.0938 | 0.0076 | N/A | N/A | 4/1/1/0/0 |
| minimum_joint_moment_temporal_0.0001/other | 4/12467 | 0.1653 | 0.0754 | 0.0065 | N/A | N/A | 4/2/2/0/0 |
| minimum_joint_moment_temporal_0.001/static | 4/16766 | 0.0974 | 0.0669 | 0.0027 | 0.0860 | 0.0847 | 4/4/4/2/2 |
| minimum_joint_moment_temporal_0.001/walk | 11/874 | 0.3878 | 0.1319 | 0.0057 | N/A | N/A | 11/10/10/0/0 |
| minimum_joint_moment_temporal_0.001/squat | 4/12378 | 0.0643 | 0.0551 | 0.0041 | N/A | N/A | 4/4/4/0/0 |
| minimum_joint_moment_temporal_0.001/jump | 4/7640 | 0.2757 | 0.0942 | 0.0072 | N/A | N/A | 4/1/1/0/0 |
| minimum_joint_moment_temporal_0.001/other | 4/12467 | 0.1653 | 0.0751 | 0.0065 | N/A | N/A | 4/2/2/0/0 |
| minimum_joint_moment_temporal_0.01/static | 4/16766 | 0.1266 | 0.0703 | 0.0029 | 0.0912 | 0.0878 | 4/4/4/2/2 |
| minimum_joint_moment_temporal_0.01/walk | 11/874 | 0.3974 | 0.1474 | 0.0059 | N/A | N/A | 11/10/10/0/0 |
| minimum_joint_moment_temporal_0.01/squat | 4/12378 | 0.0690 | 0.0543 | 0.0041 | N/A | N/A | 4/4/4/0/0 |
| minimum_joint_moment_temporal_0.01/jump | 4/7640 | 0.2676 | 0.0968 | 0.0084 | N/A | N/A | 4/1/1/0/0 |
| minimum_joint_moment_temporal_0.01/other | 4/12467 | 0.1714 | 0.0745 | 0.0065 | N/A | N/A | 4/2/2/0/0 |

## v2 对照：底托的实际影响

| 配置 | v2 零载/低于底托脚帧 | v3 底托触限脚帧 | 改变帧/共同帧 | 分脚力变化 RMS BW | v2→v3 力平衡 RMS BW | 平衡目标 RMS 增量 |
|---|---:|---:|---:|---:|---:|---:|
| physics_0 | 1520/1579 | 1580 | 48182/50125 | 0.0678 | 0.0953→0.0986 | 0.0024 |
| legacy_0 | 1203/1289 | 1251 | 34745/50125 | 0.0245 | 0.2258→0.2198 | -0.0057 |
| minimum_contact_wrench_0.0001 | 1089/1093 | 1099 | 31529/50125 | 0.0171 | 0.0953→0.0986 | 0.0024 |
| minimum_contact_wrench_0.001 | 884/885 | 885 | 31523/50125 | 0.0170 | 0.0954→0.0987 | 0.0024 |
| minimum_contact_wrench_0.01 | 403/392 | 392 | 31375/50125 | 0.0168 | 0.0958→0.0991 | 0.0024 |
| minimum_contact_wrench_temporal_0.0001 | 1020/1034 | 1027 | 45104/50125 | 0.0171 | 0.0953→0.0986 | 0.0024 |
| minimum_contact_wrench_temporal_0.001 | 649/663 | 646 | 45174/50125 | 0.0170 | 0.0954→0.0987 | 0.0024 |
| minimum_contact_wrench_temporal_0.01 | 226/239 | 213 | 45221/50125 | 0.0172 | 0.0961→0.0995 | 0.0024 |
| minimum_joint_moment_0.0001 | 1152/1169 | 1183 | 23519/50125 | 0.0170 | 0.0953→0.0986 | 0.0024 |
| minimum_joint_moment_0.001 | 1127/1139 | 1144 | 23503/50125 | 0.0170 | 0.0953→0.0986 | 0.0024 |
| minimum_joint_moment_0.01 | 1006/1011 | 1005 | 23305/50125 | 0.0169 | 0.0954→0.0987 | 0.0024 |
| minimum_joint_moment_temporal_0.0001 | 1152/1255 | 1173 | 48301/50125 | 0.0171 | 0.0953→0.0986 | 0.0024 |
| minimum_joint_moment_temporal_0.001 | 810/870 | 810 | 48379/50125 | 0.0171 | 0.0954→0.0987 | 0.0024 |
| minimum_joint_moment_temporal_0.01 | 341/372 | 328 | 48612/50125 | 0.0175 | 0.0959→0.0992 | 0.0024 |

| 正需求子集平衡对照 | 帧 | v2 力残余 BW | v3 力残余 BW | 增量 BW | 分脚力变化 RMS BW |
|---|---:|---:|---:|---:|---:|
| physics_0 | 49665 | 0.0687 | 0.0689 | 0.0002 | 0.0660 |
| legacy_0 | 49665 | 0.2088 | 0.2090 | 0.0002 | 0.0015 |
| minimum_contact_wrench_0.0001 | 49665 | 0.0687 | 0.0689 | 0.0002 | 0.0025 |
| minimum_contact_wrench_0.001 | 49665 | 0.0687 | 0.0689 | 0.0002 | 0.0020 |
| minimum_contact_wrench_0.01 | 49665 | 0.0693 | 0.0695 | 0.0002 | 0.0010 |
| minimum_contact_wrench_temporal_0.0001 | 49665 | 0.0687 | 0.0689 | 0.0002 | 0.0024 |
| minimum_contact_wrench_temporal_0.001 | 49665 | 0.0688 | 0.0689 | 0.0002 | 0.0019 |
| minimum_contact_wrench_temporal_0.01 | 49665 | 0.0698 | 0.0700 | 0.0002 | 0.0030 |
| minimum_joint_moment_0.0001 | 49665 | 0.0687 | 0.0689 | 0.0002 | 0.0019 |
| minimum_joint_moment_0.001 | 49665 | 0.0687 | 0.0689 | 0.0002 | 0.0017 |
| minimum_joint_moment_0.01 | 49665 | 0.0687 | 0.0689 | 0.0002 | 0.0015 |
| minimum_joint_moment_temporal_0.0001 | 49665 | 0.0687 | 0.0689 | 0.0002 | 0.0026 |
| minimum_joint_moment_temporal_0.001 | 49665 | 0.0688 | 0.0689 | 0.0002 | 0.0022 |
| minimum_joint_moment_temporal_0.01 | 49665 | 0.0695 | 0.0697 | 0.0002 | 0.0036 |

上表隔开非正需求的强制全零效应；正需求时序状态仍来自原完整预测，不能解释为重新求解的反事实。非正需求 460 帧的独立平衡分账保留在摘要 balance_partition。

输出改变阈值为最大归一化 wrench 差 >1e−9；平衡目标为 COM 换点六维残余，力/BW、矩/BW·H。底托还能改变其他锥边界的解，时序项可传递影响，因此不把“只改变原 Fn=0 的帧”当作结论。非正需求安全门的变化也包含在上表，原始分母、P95/最大变化另存摘要。

## 下游状态、回归与访问

本轮没有官方有限赢家。按用户确认，未生成 s8_core2a_xpred_freeze_candidate_v3.json，未运行 floor/mu/裸骨赢家敏感性，未运行赢家 F_K 三链传播或缺陷表 A/B；128 路既有需求仍全部只读验 SHA。脚本保留有限官方赢家前置门禁，无法将结构顺序兜底或诊断子集名次直接送入这些步骤。v2 传播历史结果不冒充本轮新结果。

唯一 pytest 1082 通过（既有 986＋新增 96）；13 项外部数据依赖测试（10 OpenCap、3 Grand Challenge）及 3 项 Han 封存测试明确跳过，不计通过。前端 21 通过、2 原有 HTTP 集成测试跳过。

strace -f -s 4096 -yy：20 份已闭合跟踪；封存 payload 0、外部锁定 payload 0、主树越界 0、外盘外运行写入 0、共同根枚举 0、路径截断 0、未解析调用 0。1175 个登记输入 SHA 不变，v1/v2 代码、测试及旧产出不覆盖。

全预测运行 16.11 min；固定 OpenSim 4.6 Python、四项数值库单线程，最多两个计算 worker。重产出/日志/缓存仅在 `/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261130_s8_core2a_v3_interior_cone_cv`。

复跑：run_s8_core2a_v3.sh 包裹 prepare → tests → run predict → diagnostics → cv → conflicts → positive_diagnostic → science → regression/frontend/accept_tests → manifest → access_audit → summary。无有限官方赢家时下游停止；新代次必须使用新输出目录，不覆盖现有收据。
