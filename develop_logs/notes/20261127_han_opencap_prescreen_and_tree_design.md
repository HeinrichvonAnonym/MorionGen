# Han / OpenCap：纯源预筛与零耦合固定树审阅

本轮为了在 IK 前识别贴点布局、标签对应和可观测性风险，完成了 **Han 408 条保留记录＋7 条既有排除记录核验、OpenCap 全部 170 条**的纯源检查，并提交两份固定树提案。**现在不能将两源直接标为“布局无冲突、可启动全量 IK”**：OpenCap 出现未登记的骨盆相对左右反转、若干同段编号互换线索，以及 subject8 两条标定之间的对应冲突；Han 有较多布局候选和局部对应异常，41 点静态变体仍不具备动态集检测与映射资格。

没有运行骨架标定、IK、原生模型回读或发证，没有新增除名、改标签、换标定、缩分母。`A_qualified=false / k2_0_allowed=false` 保持不变。

**完整分母与掩码结果。** 下表“点”均指一帧中的一个 XYZ 观测，不是标记名称数；“未剔除”只表示现有纯源掩码未标记，不是独立精度认证。

| 项目 | Han 保留集 | OpenCap 原始集 |
|---|---:|---:|
| 演员／记录／帧 | 7／408／1,597,235 | 10／170／86,582 |
| 原生字段槽位／原始有效点 | 157,993,396／157,931,490 | 4,440,206／4,440,206 |
| 表面语义明确的槽位／原始有效点 | 153,223,708／153,161,802 | 4,093,878／4,093,878 |
| 上述表面点中，现有掩码未剔除 | 152,133,892 | 4,093,563 |
| 另列辅助／计算字段点数 | 4,738,938 个头部辅助点 | 346,328 个 HJC 计算点 |
| 另列 41 点静态变体 | 30,750 点；检测与表面对应未获支持 | — |
| 原始短缺失／长有界缺失／边界缺失 | 2,374／11,366／48,166 | 0／0／0 |
| 短跳变原因掩码点 | 887,416 | 105 |
| 几何异常检测器新增点／其中 >100 ms 保护点 | 140,494／130,203 | 210／198 |
| 仅连续性用途的可修复点 | 597,660 | 117 |
| 标定或评分使用的修复点 | **0** | **0** |

Han 原始 **415 条／1,625,112 帧**没有缩减：六条既有头点冲突和一条 `POINT:USED=0`（7,729 帧）保留原处置和完整证据；六条原头部反转计数合计 **17,301 帧**逐条复现。保留集无整条原生表面字段全缺测记录；结构性缺字段另列，不算新增原始点。Han 41 点静态的 30,750 点都可读取，但全部缺少动态标定支持；OpenCap static 附加四点共 24,524 点也缺少两条动态标定的时序检测参数。单点肩带等组还缺少同段点对见证，不能把未产生异常掩码解释为检测充分。

字段盘点修正了旧文字说明：Han 为 **399 条 99 点、7 条 96 点、1 条 85 点、1 条 41 点**；OpenCap 为 **160 条 51 字段＋10 条 static 的 55 字段**。全部原生字段保留。Han 三个额外头字段不能直接当作独立表面点：抽样接近中点构造，但全量与相应中点的最大差达 80.4 mm，并非恒等关系。

数值、掩码与原生分母见 [全量结果](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/run_v1/summary.json)、[分语义统计及缺测账本](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/run_v1_review_v2/summary.json)。核心统一字段视图中的补空槽位不进入上述原生分母。

**发现的风险与 10% 口径。** 10% 只表示受线索影响的动作占比，不是点距幅度阈值。布局候选定义为动作点对中位距越过原两条标定冻结的既有界限；25% 保护、8 倍稳健尺度、1 秒上下文和 100 ms 修复端点上限均未调整。以下候选不是已确认重贴。

| Han 演员 | 布局候选／保留记录 | 同一分子／原始记录 | 保留口径 >10% |
|---|---:|---:|---|
| s001 | 6/66（9.09%） | 6/67 | 否 |
| s002 | 13/64（20.31%） | 13/68 | 是 |
| s003 | 19/68（27.94%） | 19/69 | 是 |
| s004 | 7/47（14.89%） | 7/47 | 是 |
| s005 | 9/63（14.29%） | 9/63 | 是 |
| s006 | 7/70（10.00%） | 7/71 | 否，恰为 10% |
| s007 | 5/30（16.67%） | 5/30 | 是 |

Han 共 **66/408** 条布局候选（相对原始分母为 **66/415**），不与七条已排除记录混为新增确认缺陷。新增确认“重贴”或已确定唯一正确标签的记录均为 **0**；这些候选的成因仍未定，41 点 static 的动态布局不可检查。下述有向反转是可复现的几何矛盾，不等于已经确定错误标签和处置。主要证据如下。

- **头部：** 407 条、1,596,485 帧上的四种头部支撑平面均未发现新增有向反转；第 408 条是无同名头簇的 41 点 static，明确不可检查。这个结论不扩张为全身标签全部正确。
- **s003/taichi_1：** 左大腿 `l_hip_grtr/l_knee_lat` 跨动作中位距跨度 **216.65 mm**；该条相对标定均值偏离 **206.94 mm**，动作内偏差 P95 **193.67 mm**。原时钟约 3 秒处出现明显距离阶跃，随后还有缺测尾段。骨盆在 **7.440–7.748 秒的 78/2,884 个有效四点帧**出现前后左右方向反向；这些帧已被纯源掩码标记。ASIS 对调假设仍有 23.33 mm 距离 RMS，且次优假设接近，不能认定单一互换即可解释整条。
- **同段编号线索：** s005 的 `lambadadance_1`、`step_3` 均由 `l_shank_antprox ↔ l_shank_postdist` 假设降低点距 RMS 中位数，约 **32→9 mm**，分别在 5,329/5,329、2,830/2,830 个完整帧中胜出。s002/hopping_4 的 `r_foot_med ↔ r_foot_navi` 假设约 **14.02→1.14 mm**，但只在 2,076/2,976 帧中胜出，提示动作内对应变化或其他非恒定问题。均未改名或新增处置。
- **大变化不等于重贴：** s001/chair_3 的右大腿点距随动作降低后恢复，且动作内偏差较大；源几何不足以区分软组织、标记滑移及跟踪错误。不能将这些候选直接当作应除名动作。

OpenCap 的合并标定界限扫描给出 **6/170** 条布局候选：subject11/squatsAsym1、subject4/STSweakLegs1、subject6/DJ1、subject6/DJ2、subject7/STSweakLegs1、subject9/DJAsym2。subject6 为 2/17（11.76%）；其余涉及演员各 1/17。进一步核查发现：

| OpenCap 记录 | 原始几何证据 | 距离对应假设，仅诊断 |
|---|---|---|
| subject7/DJAsym2 | **231/231 帧**骨盆后侧相对前侧左右反向；231 帧均仍未被质量掩码剔除 | PSIS 左右对调使距离 RMS 中位数 **40.76→5.16 mm**，212/231 帧胜出；次优 5.92 mm，具体改名仍需审阅 |
| subject4/STSweakLegs1 | 左大腿布局冲突 | `L_thigh1 ↔ L_thigh3`：**25.21→2.88 mm**，1,774/1,774 帧胜出 |
| subject6/DJ1、DJ2 | 右大腿布局冲突 | `r_thigh3 ↔ r_thigh5`：**20.86→1.68、20.85→1.42 mm**，分别 240/240、234/234 帧胜出 |
| subject7/STSweakLegs1 | 左小腿 `L_sh2/L_ankle` 跨动作跨度 **131.41 mm**；该条动作内 P95 仅 9.22 mm | `L_sh2 ↔ L_sh3`：**76.45→3.51 mm**，2,161/2,161 帧胜出 |
| subject9/DJAsym2 | 右大腿布局冲突 | `r_thigh3 ↔ r_thigh5`：**18.85→2.04 mm**，261/261 帧胜出 |

subject11/squatsAsym1 在所查单次互换假设中仍以原对应最好，保留为布局/形变未定线索。骨盆反转的 subject7/DJAsym2 **不在上述六条点距候选中**，说明单靠点距宽界会漏掉手性问题。subject7 合并两类线索涉及 2/17 条。手臂相对方向负值在大量动作中出现，涉及真实肘部运动和前臂旋转，不能直接计为左右标签错误。

原始与筛后全部点对中位数、跨度、动作内 P95、标定差均已保存；上述互换分析覆盖全部布局候选体段，并另查全部骨盆方向矛盾。证据见 [单次互换假设](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/single_interchange_review/results.json)、[骨盆手性及全部 24 种对应](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/pelvis_chirality_review/results.json)。没有把诊断最优排列用作输出标签。

**标定动作核对。** Han 原 14 条选择全部不变，单个演员两条标定的最大点对中位差为 **18.59–40.31 mm**；没有出现分别按各动作既有 25%/8 稳健尺度建立的宽带不相交。但不少点对的动作内中央距离带不重叠，不能据此宣布固定刚体几何已经成立。

OpenCap 原 **20 条 walking＋squats**全部不变，其他 150 条仍含 static。**subject8 明确存在标定布局冲突**：`r_thigh2/r_thigh5` 在 squats1、walking1 的中位距分别为 **66.98、115.00 mm**，差 **48.02 mm**，各动作宽带不相交；`r_thigh3 ↔ r_thigh5` 假设将两动作对应距离 RMS 中位数由 **22.42 降至 2.71 mm**，在 walking1 的 **129/129 帧**中胜出。不能只用两条动作决定哪条的标签正确。其余九位演员最大标定点对差为 4.89–14.69 mm，未出现同类宽带不相交。

合并两标定生成的检测包络本身容纳二者差异，不能用“标定未越过合并包络”证明标定相容。subject8 两条标定均进入待审清单（涉及 2/17 条，不能算作已确认两条坏记录）。OpenCap 合并布局、骨盆和标定线索共涉及 **9/170 条待审记录**，仍全部保留。详见 [标定连续量对照](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/run_v1_review_v2/calibration_review.json)、[两标定直接对应核查](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/calibration_correspondence_review/results.json)。

**时钟与来源边界。** 所有帧沿用原 C3D/TRC 时钟、单位与 SHA。Han 的 `PROCESSING:Creation date/time` 仅生成描述性创建时间邻接，采集时间含义和时区未获验证；OpenCap 未获得绝对采集时钟。没有用文件名顺序代替采集顺序。核心回执中自带的 `chronological_transitions` 不作为采集顺序结论，权威状态为“绝对采集时钟未验证”。

**固定树与绑定提案。** 两源均采用父坐标系的固定关节偏移、`child_frame_offset=[0,0,0]`、零耦合器、各段 ZXY 旋转表达。根部保留自由世界位姿。以下只验证了有向无环父树、绑定名单及接口语义；没有拟合数值偏移或生成 OSIM。

- **Han 17 段：** `Pelvis→Thorax→Head`；`Thorax→左右 ShoulderGirdle→UpperArm→Forearm→Hand`；`Pelvis→左右 Thigh→Shank→Foot`。主干 96 个具有表面位置说明的字段中，95 个进入候选绑定，`trunk_abdl` 单列腹部辅助。原始 Z-up 与标定几何相符，目标 Y-up，拟议换基 `(x,y,z)→(x,z,-y)`；预筛本身未旋转原观测。
- **OpenCap 14 段：** 同样的躯干、双肩带、双臂和双腿分支，**不增设 Head、Hand**。47 个动态表面字段进入候选绑定；static 多出的四个膝踝内侧表面字段保留。原 Y-up、重力沿 −Y；提供方模型的重力/连接仅作声明证据，不采用其 IK 轨迹作真值。

| 体段 | Han 主干每侧/每段候选绑定 | OpenCap 候选绑定 |
|---|---|---|
| Head | 5：`head_top, head_l_ant, head_r_ant, head_l_post, head_r_post` | 0；无头部点簇→头胸不可观测 |
| Thorax | 5：`trunk_c7, trunk_manu, trunk_xyph, trunk_t8, trunk_t12` | 3：`C7, R_Sternum, L_Sternum` |
| Pelvis | 9：`pelvis_{l,r}_{asis,psis,ilcr}`、`pelvis_l, pelvis_r, pelvis_sac` | 4：`r.ASIS, L.ASIS, r.PSIS, L.PSIS` |
| ShoulderGirdle | 各 1：`trunk_{l,r}_acro` | 各 1：`L_Shoulder / R_Shoulder` |
| UpperArm | 各 6：侧前缀＋`sho_ant, sho_post, bicep, tricep, elb_lat, elb_med` | 各 3：`L_/R_`＋`humerus, elbow_med, elbow_lat` |
| Forearm | 各 4：侧前缀＋`farm_ant, farm_post, wri_lat, wri_med` | 各 3：`L_/R_`＋`forearm, wrist_radius, wrist_ulna` |
| Hand | 各 2：侧前缀＋`hand, thmb`；拇指是否适合作固定手段绑定待审 | 0；无独立手段旋转观测 |
| Thigh | 各 10：侧前缀＋`hip_grtr, thigh_antprox, thigh_postprox, thigh_postdist, thigh_antdist, thigh_ant, thigh_med, thigh_pos, knee_lat, knee_med` | 左 5：`L_thigh1..4, L_knee`；右 6：`r_thigh1..5, r_knee`；static 各加 `L_mknee / r_mknee` |
| Shank | 各 7：侧前缀＋`shank_antprox, shank_postprox, shank_postdist, shank_antdist, shank_med, ank_lat, ank_med` | 左 4：`L_shank_antsup, L_sh2, L_sh3, L_ankle`；右 5：`r_shank_antsup, r_sh2, r_sh3, r_sh4, r_ankle`；static 各加 `L_mankle / r_mankle` |
| Foot | 各 8：侧前缀＋`foot_heel, foot_lat, foot_m5, foot_m2, foot_toe, foot_m1, foot_med, foot_navi` | 各 3：`L_/r_`＋`calc, 5meta, toe` |

表内侧前缀简写不改原标签。完整原始标签（含 `QTMMod_`）、来源位置语义、材料体段栏、各变体候选归属及每段点数见 [逐字段审阅附表](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/design_appendix/marker_source_semantics.md)，另有 [机器清单](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/design_appendix/marker_source_semantics.csv)。Han 的 `head_l/head_r/head_front` 保留为辅助，41 点 static 的全部 `s006_*` 名称单列，**不建立到动态集的别名**。OpenCap 的四个非表面计算字段精确为 **`R_HJC, L_HJC, R_HJC_reg, L_HJC_reg`**；其余动态 47 字段及 static 附加的 `r_mknee, r_mankle, L_mknee, L_mankle` 按原表面字段分别登记，计算点不参与表面布局、标定或独立真值统计。

Han 85 点 `s003/taichi_1` 相比主干少 `l_shank_postdist, l_shank_med, l_foot_m5, l_foot_m2, l_foot_toe, l_foot_m1, l_foot_med, l_foot_navi, r_thigh_antdist, r_thigh_ant, r_thigh_pos`；左足仅两个表面点，不能授予完整独立旋转观测。41 点 static 保留独立布局和原时钟，只作来源盘点及本布局内描述，不参与当前动态共同体型标定。s006 继续使用原 `jumpingjack_1 + walk_1`；其余 12 条 Han 标定也不替换。

单点肩带不能独立确定段旋转；两点手/足不能独立确定绕连线的旋转。全树能否借关节约束获得足够秩，必须以后由实际固定几何和逐帧观测检查，不能用 ROM 或约定姿态冒充观测。Han 官方补充材料把肘上髁列入 Forearm、踝骨性标记列入 Foot，与解剖位置说明存在归属分歧；本提案分别放 UpperArm、Shank，并明确等待审阅。材料对 `thigh_postdist` 的位置文字还重复写“前侧”，与名称矛盾；附表保留此歧义，不据此改名。肩带只是运动学承载段，不是已验证肩胛/锁骨解剖框架。机器提案见 [Han](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/run_v1/han/tree_design.json)、[OpenCap](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/run_v1/opencap/tree_design.json)。

**批准 ROM 的覆盖设计。** 依据现有公共特征策略和 `rajagopal_gold_v1`，不因来源名为 Han 就替换为 B3D 契约。

| 公共特征（双侧） | 拟议绑定与零位 | 当前限制 |
|---|---|---|
| shoulder | 上臂/前臂长轴相对固定胸部解剖基，沿用批准镜像与球关节图表 | 肩带自由度、胸部基和关节锚点未验证 |
| hip | 大腿/小腿长轴相对固定骨盆基 | 不以提供方 HJC 当独立髋中心真值 |
| knee | 大腿/小腿有符号屈曲；共线长轴为零，后向屈曲为正 | 未证明解剖单铰链或全部旋转可观测 |
| ankle | 足前向在小腿矢状基中的俯仰；足前向垂直小腿长轴为零，背屈为正 | 单足复合角，不授独立距下或 MTP 资格 |

拟议解剖基为 x 前、y 上、z 右，必须固定到相应体段，不能直接把世界轴当解剖轴。肩/髋沿用 θ 从 −y 起、φ=atan2(z,x) 的图表；左侧先镜像 z。ψ 零位分别取最小摆动后的前向（肩）或后向（髋）参考，正向遵循外旋约定。远端长轴近平行时，既有图表将 ψ 记为未定义，不能填零通过 ROM；完整逐侧绑定与图表见 [ROM 绑定提案](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/design_appendix/approved_feature_binding_proposal.json)。

肘、腕、头胸只按实际观测报告，不新增批准范围。现有特征构建器只支持 `pig17/bvh65`，且肩/肘表达依赖远端腕锚点；OpenCap 14 段不能通过伪装 PiG 或补虚拟可观测手/头节点来过门。后续需要显式支持来自前臂表面点的运动学末端锚点及缺失通道策略，并完成已知状态/微扰检查；这些锚点也不是新增真实表面观测。

**审阅需要拍板的事项。** 建议先审以下三组问题，再批准下一轮；本轮没有代为处置。

1. OpenCap subject7 骨盆反转、五条同段编号互换线索，以及 subject8 两标定冲突：确认来源处置和标定对应策略。尤其不能直接用混合对应的 subject8 标定共同布局。
2. Han 的 66 条布局候选中哪些属于可接受表面形变、哪些需要更深入源审查；优先看 taichi_1、s005 两条左小腿和 s002/hopping_4。41 点 static 继续完整保留、映射未获资格，不换原 14 条标定。
3. 是否采用上述 17/14 段父偏移树、肩带承载段及肘/踝标记归属；Han 拇指点是否保留固定手段绑定或改作辅助；批准 OpenCap 的明确缺头/缺手特征范围及后续接口工作。所有数值几何、标记局部位置和可观测秩仍待下一轮验证。

**验证与保全。** 10 项自检通过；578 条保留记录的独立交付核验通过，检查原生分母、完整名单、保存掩码、长异常保护、100 ms 边界和零修复观测输入。C3D/TRC 均与冻结解码核对；直接及传递依赖检查没有加载 `frozen_historical`。环境沿用登记 OpenSim 4.6 / Python 3.11.15，CPU、数值库单线程，未安装或修改依赖。独立核验首轮因重复解压主动中断，缓存解码后完成；首轮日志与实现保留，未改变预筛数值。图形的最终版本保留完整原时钟及缺测尾段。

执行前后 **3,350/3,350 冻结资产**一致；原有 **2,603 项 Git 跟踪文件**零变化；主树 **406,966 项普通文件/符号链接记录**全量一致（不遍历链接、不含共享 `.git` 存储），master 引用未变，主树 `plans/` 包含在保护快照中，目标工作树未创建 `plans/`。核心、看板与全部既有配置均未改。

本轮证明了完整来源覆盖、既有解码一致性和上述纯源几何矛盾，**没有证明**固定刚体模型可解释全部动作、骨内解剖精度、独立测量误差界、全身旋转可观测性、数值偏移、IK 收敛、ROM 绑定通过或任何 K/X/KX/载荷资格。发现的最优对应只用于诊断，现有七条 Han 处置之外没有新增源除名。

证据入口：[交付索引](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/handoff.json)、[独立核验](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/run_v1_review_v2/delivery_audit.json)、[保护区复核](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/preservation_after.json)。四份大核心回执以逐字节验 SHA 的无损 gzip 随提交保存，本地原 JSON 保留；[存储索引](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/receipt_storage.json)给出恢复方法。原时钟曲线：[Han](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/figures/han_full_clock.png)、[OpenCap](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_han_opencap_prescreen/figures/opencap_full_clock.png)。提交后停止，等待审阅后再启动后续标定、IK 与发证。
