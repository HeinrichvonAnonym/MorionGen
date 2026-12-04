# S9-Load / X5：GC 膝接触力与 OrthoLoad 椎体负荷审计

膝力与 L5/S1 的最终业务措辞均为 **“仅为 evalkit 测得量”**。本轮不签发动力学或解剖资格；`force_eligible=false`、`X_qualified=false`。有效对照只接纳四分支共同成功的 SO 样本；失败输出仅列诊断，不计通过。

## 事前协议与执行边界

协议 SHA-256：`0be955adcd5c3e2f6fb1b384cc6c4e44e6343b24221c9fb720ab17569dfffc26`。在首条真实 JRF 前锁定：窗口 RMSE ≤0.50 BW、峰值绝对误差 ≤0.75 BW、峰值相对误差 ≤20%、r ≥0.80、reserve RMS ≤5 Nm / 峰值 ≤25 Nm、SO 失败率 ≤5%，并要求四位独立受试者和可用核心动作覆盖。以上是工程参照界值，全部合取；缺证据不通过，不是临床标准。L5 相对排序预登记 ρ ≥0.80、倍率相对误差 ≤30%、至少两患者及三类共有活动；不验证绝对 N。

J 固定为 `minimum_joint_moment_temporal/0.0001`，L 为 `legacy/0`；v3 偏置锥 `μ=0.8, f_floor=0.005, τ0=0.02 s`，需求先做 10 Hz 匹配低通，输出不再滤波。Fmax、最优肌纤维长度、肌腱松弛长度、羽状角及 SO 指数 2 均未改变；knee ≤140°，subtalar 锁定。

原 2 小时上限由用户在运行中明确扩展为“允许固定面板超出 2 小时，直到全部分支完成”。仍最多两个数值 worker、四项数值库单线程；每个受试者×可用核心动作族按字典序取首条，缺少上下文或原始观测的原因在选择前登记，不因负荷误差或 SO 失败换样本。

| Timing pilot | 实耗 s | 分支完成/尝试 | SO 输出样本（四链合计） | SO/JRF 每样本 s |
|---|---|---|---|---|
| sc_bouncy_og3 | 713.0 | 36/36 | 356 | 1.959 |
| sc_2legsquat1 | 9258.7 | 8/8 | 5824 | 1.579 |

按较慢 pilot 的每样本成本、初始化余项和 25% 余量估算，70 条来源预选记录在理想双 worker 调度下约需 17.67 小时。该数是原始来源与 SO 短段条件下的调度分母，不代表这些记录均已通过抗混叠后的评分上下文核验。参考 IK 已预先准备，未计入估算；窗口初始化和负载不均还可能增加耗时。用户批准延时发生在慢 pilot 完成前；固定面板按来源规则选定，随后未换样本。

## 来源、同步与分母

| 来源层 | 记录/帧 | 解释 |
|---|---|---|
| GC Phase A 保留 | 172 | Comp1/3/4/5/6 layout1；C2 35 条 FAIL 与 54 个隔离成员未恢复正式资格 |
| 膝力配对候选 | 136 | 逐条保留单位、时钟、外力表达和未测支撑原因 |
| 源观测完整 | 80 条 / 13251 帧 | 不使用负荷残余门禁 |
| 来源预选（未等同于最终评分合格） | 70 | 原始来源与 SO 短段条件下的预选；纠正后滤波上下文仅在固定面板逐条核验 |
| 固定面板 | 7 条 / 4 人 | JW 在 Comp1/4 合并聚类 |
| 完成与共同成功 | 7 条 / 2044 SO 样本 | 样本分母保留失败与边界账，不将成功子集当总体通过率 |

| 届 | 配对 | 源合格记录 | 源合格帧 |
|---|---|---|---|
| 1 | 24 | 14 | 343 |
| 3 | 50 | 35 | 5518 |
| 4 | 16 | 15 | 4186 |
| 5 | 15 | 9 | 2433 |
| 6 | 31 | 7 | 771 |

Comp1/4 四传感器仅提供轴向载荷与内/外侧分室，不将缺失剪力置零以伪造总力范数。Comp3/5/6 六轴 eTibia 使用 lbf→N（4.4482216152605）和 inch·lbf→Nm（0.1129848290276167）。原生 OpenSim 为 Y-up；实验室 Z-up 映射为 `(x,z,-y)`。eTibia +Z 为胫骨托盘下向压缩；未独立认证植入物安装旋转，`-native tibia Fy` 仅作为轴向压缩代理，总力范数单独报告。

保持原始绝对时间，不归零时钟、不拟合时延。同步 GRF 的 COP 为 mm；Comp1 Mz 为 Nmm，其余同步 Tz 为 Nm；力矩统一换至世界原点。原始设备 Nmm 力矩经换点与同步 Tz 的同刻核对如下；Comp5 的时钟/发布处理差异未由波形偏移消除。

| 届 | Tz RMS Nm | 最大 Nm | 竖直力 RMS N |
|---|---|---|---|
| 3 | 0.0000927 | 0.000610 | 0.000483 |
| 4 | 0.0001228 | 0.001523 | 0.000832 |
| 5 | 0.5189350 | 3.431582 | 6.009724 |

Comp3/4/5 使用原生 C3D 板角点。无独立板轮廓的 Comp1/6，仅在一脚具有独立光学腾空证据、另一脚可接触且唯一板承载 >20 N 时允许唯一归属；双脚同板/跨板/座椅/手支撑/缺测保持未知。COP 落入鞋部标记凸包仅留作条件性诊断，不作最近邻分配。足部空载零只由独立腾空证据支持。完整 136 行原因账见摘要 `paired_ledger` 和外盘来源账。

另对认证配对试次的原生 C3D 参数逐条复核所用 collection 板角点；保留源成员 SHA 与压缩包 SHA，不修改面板或门槛。结果如下（`identical` 表示角点数值完全一致）：

| 届 | 原生板角点核对 |
|---|---|
| 3 | {'different': 45, 'identical': 5} |
| 4 | {'identical': 4, 'different': 12} |
| 5 | {'different': 9, 'identical': 6} |

角点最大差异 3.159e-09 m。使用逐试次角点重新计算相同的严格多边形包含判据，在 37524 个源帧中有 0 个足—板包含结果变化，涉及 0 帧；没有增加几何容差或改变接触门槛。

## 固定肌骨适配与三链结果

五个模型从固定 Rajagopal2023 和 Phase A 七段几何单跳派生，按独立人体质量缩放惯性。Comp1/3/4/5 的质量/身高来自发布方说明；Comp6 的 70 kg / 1.72 m 来自[第六届受试者论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC6056185/)。缺失上肢使用模型中立约定，未创造新头部质量。肌肉路径继承、关节耦合平移未按骨级解剖重新认证，表面关节中心与躯干惯性均是明确限制。

初版适配将表面局部坐标系直接当作原生骨段坐标系，已停止并完整保留为工程失败证据；没有用于正式归因。修正版只用冻结近端—远端关节连线的最小旋转转换标记模板，未读取负荷来估参。其剩余参考标记拟合误差仍单列；这些误差不能归入肌肉共收缩一项。

| 受试者/届 | 试次 | 动作 | 整条参考 IK marker RMS 均值 m | 源帧 | 共同网格帧 | 共同成功 SO |
|---|---|---|---|---|---|---|
| JW/1 | jw_mtgait_10 | walk | 0.0267 | 16 | 18 | 0 |
| SC/3 | sc_bouncy_og3 | walk | 0.0752 | 119 | 168 | 0 |
| JW/4 | jw_2legsquat1 | squat | 0.0595 | 1634 | 3389 | 1548 |
| PS/5 | ps_2legsquat1 | squat | 0.0744 | 1120 | 2199 | 495 |
| PS/5 | ps_ngait_og_ss1 | walk | 0.0732 | 22 | 19 | 0 |
| DM/6 | dm_crouch_og3 | walk | 0.0573 | 21 | 39 | 0 |
| SC/3 | sc_2legsquat1 | squat | 0.0737 | 1398 | 2909 | 1 |

| 试次 | 原生分支可用/所需 | 补算/复用 | 原生分支异常 | SO 输出样本（四链合计） | SO 失败样本（四链合计） | 指标有效样本 |
|---|---|---|---|---|---|---|
| jw_mtgait_10 | 8/8 | 4/4 | 0 | 40 | 22 | 0 |
| sc_bouncy_og3 | 36/36 | 18/18 | 0 | 356 | 311 | 0 |
| jw_2legsquat1 | 20/20 | 10/10 | 0 | 6796 | 32 | 1548 |
| ps_2legsquat1 | 84/84 | 42/42 | 0 | 4464 | 218 | 495 |
| ps_ngait_og_ss1 | 4/4 | 2/2 | 0 | 40 | 22 | 0 |
| dm_crouch_og3 | 12/12 | 6/6 | 0 | 84 | 25 | 0 |
| sc_2legsquat1 | 8/8 | 4/4 | 0 | 5824 | 4128 | 0 |

指标有效样本共 2043，来自 2 名受试者；每个窗口至少三个共同成功样本。原生程序完成不代表逐帧 SO 成功。四条已选步行试次均无足够的最终滤波上下文，**未满足四人、两类动作的有效负荷指标覆盖要求**。

参考链使用原始有效下肢标记的原生 IK；降级链序列化标准 21 关节位置输入，仅七个可观测下肢段参与冻结 K2.0，未给 K2 参考角度或未来帧。主预测链的轮廓与接触由 F_K 原生足部几何和固定静立标定高度给出，不使用动态参考接触标签。GC 适配使用单独作用域绑定，未加入冻结全局 K 资格注册表。

连续原始光学观测插值至 250 Hz。GRF 先在 1,000/1,200 Hz 原生时钟上构造世界原点六维 wrench，再用 Kaiser(5) 多相 FIR 抗混叠重采样至 250 Hz，随后做相同四阶 10 Hz 低通；不滤 COP 比值。足—板所有者在每个连续源合格区间内恒定，经断言逐条核验；独立腾空脚维持物理零。反射只使用该区间数据，不跨未知缺口、不拟合时延。

首轮工程结果曾先按光学时刻取 GRF，再低通；该路径缺少原生抗混叠，已保留但不作为主表。修正仅补跑 R+GRF、F_K+GRF 两链；原运动学、原生需求以及 J/L 的 SO/JRF 文件均校验 SHA 后复用，未重跑 K2.0 或更改外力参数。修正附录在任何纠正后 SO 结果产生前登记；数值过线界值不变。

| 试次 | 抗混叠运输差异：净力 RMS BW | 净矩 RMS BW·H | 共同滤波上下文网格帧 |
|---|---|---|---|
| jw_mtgait_10 | 0.000561 | 0.000338 | 0 |
| sc_bouncy_og3 | 0.002473 | 0.000991 | 0 |
| jw_2legsquat1 | 0.001900 | 0.000559 | 3151 |
| ps_2legsquat1 | 0.001636 | 0.000614 | 1121 |
| ps_ngait_og_ss1 | 0.003334 | 0.000924 | 0 |
| dm_crouch_og3 | 0.001983 | 0.000689 | 0 |
| sc_2legsquat1 | 0.000951 | 0.000391 | 2793 |

原面板控制器墙钟 2.46 h，纠正两条 GRF 链另用 1.58 h；原 pilot 在控制器启动前已开始，参考 IK 准备不包含在该两项合计中。

SO/JRF 保持原生 step=2（125 Hz）、同一模型、相同源支撑；内部诊断低通关闭。实测膝力的轴向分量与可用总力范数插值到同一 250 Hz 网格，在连续源支持内做四阶 10 Hz 零相位低通。正式评分在四链成功交集上，额外统一剔除每连续数值区间两端各 29 个 250 Hz 网格单元（10 个 FIR、15 个低通 padding、相当于两个 SO 样本的 4 个单元），并保留未知/短段账。短步行窗口不足以覆盖完整步态周期；无有效上下文的已选试次仍保留，不替换、不计通过。

| 人 | 动作 | 源接触单支撑样本 | 源接触双支撑样本 | 共同成功样本 |
|---|---|---|---|---|
| JW | walk | 10 | 0 | 0 |
| JW | squat | 0 | 1699 | 1548 |
| SC | walk | 57 | 32 | 0 |
| SC | squat | 0 | 1456 | 1 |
| PS | walk | 0 | 10 | 0 |
| PS | squat | 0 | 1116 | 495 |
| DM | walk | 21 | 0 | 0 |
| DM | squat | 0 | 0 | 0 |

单/双支撑计数来自原始光学与板级观测标签，分母为原生 SO 输出时间支持；共同成功列另施加失败与滤波上下文门禁。动作名不替代接触证据。

### 总接触力范数（仅六轴来源）

| 人 | 动作 | 链 | 有效窗口 n | RMSE BW | 峰值误差 BW | 峰值误差 % | r | reserve RMS/峰 Nm | SO失败率 % |
|---|---|---|---|---|---|---|---|---|---|
| JW | walk | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | 12.77 / 37.26 | 50.00 |
| JW | walk | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | 16.97 / 51.10 | 50.00 |
| JW | walk | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | 44.70 / 126.15 | 70.00 |
| JW | walk | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | 49.08 / 256.73 | 50.00 |
| JW | squat | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | 1.17 / 21.34 | 0.00 |
| JW | squat | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | 0.54 / 9.44 | 0.00 |
| JW | squat | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | 2.13 / 23.61 | 0.71 |
| JW | squat | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | 2.32 / 24.73 | 1.18 |
| SC | walk | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | 19.68 / 122.69 | 83.15 |
| SC | walk | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | 20.50 / 132.09 | 89.89 |
| SC | walk | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | 45.84 / 519.23 | 91.01 |
| SC | walk | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | 43.75 / 347.81 | 85.39 |
| SC | squat | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | 14.72 / 211.81 | 98.56 |
| SC | squat | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | 15.03 / 330.85 | 98.76 |
| SC | squat | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | 12.08 / 236.94 | 60.16 |
| SC | squat | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | 9.54 / 179.38 | 26.03 |
| PS | walk | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | 14.35 / 78.13 | 30.00 |
| PS | walk | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | 11.54 / 69.33 | 10.00 |
| PS | walk | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | 50.78 / 231.34 | 80.00 |
| PS | walk | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | 65.86 / 231.66 | 100.00 |
| PS | squat | Chain1 R+GRF | 17 | 1.6612 | 1.9509 | 91.86 | 0.293 | 8.49 / 61.73 | 0.63 |
| PS | squat | Chain2 F_K+GRF | 17 | 1.8154 | 2.2609 | 106.09 | 0.314 | 6.59 / 61.68 | 0.27 |
| PS | squat | Chain3 F_K+J | 17 | 2.1388 | 2.7924 | 133.14 | 0.308 | 11.88 / 130.51 | 6.54 |
| PS | squat | Chain3 F_K+L | 17 | 2.2209 | 2.9095 | 139.41 | 0.157 | 13.51 / 148.28 | 12.10 |
| DM | walk | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | 13.83 / 54.90 | 0.00 |
| DM | walk | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | 0.87 / 8.60 | 42.86 |
| DM | walk | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | 3.20 / 27.78 | 38.10 |
| DM | walk | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | 3.06 / 24.31 | 38.10 |
| DM | squat | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | N/A / N/A | N/A |
| DM | squat | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | N/A / N/A | N/A |
| DM | squat | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | N/A / N/A | N/A |
| DM | squat | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | N/A / N/A | N/A |

### 轴向压缩代理（未认证安装旋转）

| 人 | 动作 | 链 | 有效窗口 n | RMSE BW | 峰值误差 BW | 峰值误差 % | r | reserve RMS/峰 Nm | SO失败率 % |
|---|---|---|---|---|---|---|---|---|---|
| JW | walk | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | 12.77 / 37.26 | 50.00 |
| JW | walk | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | 16.97 / 51.10 | 50.00 |
| JW | walk | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | 44.70 / 126.15 | 70.00 |
| JW | walk | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | 49.08 / 256.73 | 50.00 |
| JW | squat | Chain1 R+GRF | 4 | 3.5681 | 6.4600 | 346.48 | 0.956 | 1.17 / 21.34 | 0.00 |
| JW | squat | Chain2 F_K+GRF | 4 | 2.7261 | 4.7491 | 253.24 | 0.964 | 0.54 / 9.44 | 0.00 |
| JW | squat | Chain3 F_K+J | 4 | 3.1174 | 6.4896 | 339.69 | 0.935 | 2.13 / 23.61 | 0.71 |
| JW | squat | Chain3 F_K+L | 4 | 3.0644 | 6.1605 | 322.12 | 0.931 | 2.32 / 24.73 | 1.18 |
| SC | walk | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | 19.68 / 122.69 | 83.15 |
| SC | walk | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | 20.50 / 132.09 | 89.89 |
| SC | walk | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | 45.84 / 519.23 | 91.01 |
| SC | walk | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | 43.75 / 347.81 | 85.39 |
| SC | squat | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | 14.72 / 211.81 | 98.56 |
| SC | squat | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | 15.03 / 330.85 | 98.76 |
| SC | squat | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | 12.08 / 236.94 | 60.16 |
| SC | squat | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | 9.54 / 179.38 | 26.03 |
| PS | walk | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | 14.35 / 78.13 | 30.00 |
| PS | walk | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | 11.54 / 69.33 | 10.00 |
| PS | walk | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | 50.78 / 231.34 | 80.00 |
| PS | walk | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | 65.86 / 231.66 | 100.00 |
| PS | squat | Chain1 R+GRF | 17 | 1.5756 | 1.8264 | 86.24 | 0.299 | 8.49 / 61.73 | 0.63 |
| PS | squat | Chain2 F_K+GRF | 17 | 1.7307 | 2.1393 | 100.68 | 0.321 | 6.59 / 61.68 | 0.27 |
| PS | squat | Chain3 F_K+J | 17 | 2.0503 | 2.6705 | 127.75 | 0.312 | 11.88 / 130.51 | 6.54 |
| PS | squat | Chain3 F_K+L | 17 | 2.1236 | 2.7730 | 133.36 | 0.162 | 13.51 / 148.28 | 12.10 |
| DM | walk | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | 13.83 / 54.90 | 0.00 |
| DM | walk | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | 0.87 / 8.60 | 42.86 |
| DM | walk | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | 3.20 / 27.78 | 38.10 |
| DM | walk | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | 3.06 / 24.31 | 38.10 |
| DM | squat | Chain1 R+GRF | 0 | N/A | N/A | N/A | N/A | N/A / N/A | N/A |
| DM | squat | Chain2 F_K+GRF | 0 | N/A | N/A | N/A | N/A | N/A / N/A | N/A |
| DM | squat | Chain3 F_K+J | 0 | N/A | N/A | N/A | N/A | N/A / N/A | N/A |
| DM | squat | Chain3 F_K+L | 0 | N/A | N/A | N/A | N/A | N/A / N/A | N/A |

每项均保留有效 n；表中误差与 r 为共同成功窗口均值，reserve RMS 为窗口均值、峰为窗口最大，失败率按原生输出样本计数加权。逐窗口与逐试次原始统计在 `scores.json`；摘要另外保留包含失败 SO 输出的 `all_finite_output_diagnostic`，该栏不用于资格或归因。

| 人 | 动作 | 分量 | RMSE 增量 | 配对窗口 n | Δ BW |
|---|---|---|---|---|---|
| JW | walk | norm | degraded_gold - reference_gold | 0 | N/A |
| JW | walk | norm | degraded_J - degraded_gold | 0 | N/A |
| JW | walk | norm | degraded_L - degraded_gold | 0 | N/A |
| JW | walk | axial | degraded_gold - reference_gold | 0 | N/A |
| JW | walk | axial | degraded_J - degraded_gold | 0 | N/A |
| JW | walk | axial | degraded_L - degraded_gold | 0 | N/A |
| JW | squat | norm | degraded_gold - reference_gold | 0 | N/A |
| JW | squat | norm | degraded_J - degraded_gold | 0 | N/A |
| JW | squat | norm | degraded_L - degraded_gold | 0 | N/A |
| JW | squat | axial | degraded_gold - reference_gold | 4 | -0.8420 |
| JW | squat | axial | degraded_J - degraded_gold | 4 | 0.3913 |
| JW | squat | axial | degraded_L - degraded_gold | 4 | 0.3383 |
| SC | walk | norm | degraded_gold - reference_gold | 0 | N/A |
| SC | walk | norm | degraded_J - degraded_gold | 0 | N/A |
| SC | walk | norm | degraded_L - degraded_gold | 0 | N/A |
| SC | walk | axial | degraded_gold - reference_gold | 0 | N/A |
| SC | walk | axial | degraded_J - degraded_gold | 0 | N/A |
| SC | walk | axial | degraded_L - degraded_gold | 0 | N/A |
| SC | squat | norm | degraded_gold - reference_gold | 0 | N/A |
| SC | squat | norm | degraded_J - degraded_gold | 0 | N/A |
| SC | squat | norm | degraded_L - degraded_gold | 0 | N/A |
| SC | squat | axial | degraded_gold - reference_gold | 0 | N/A |
| SC | squat | axial | degraded_J - degraded_gold | 0 | N/A |
| SC | squat | axial | degraded_L - degraded_gold | 0 | N/A |
| PS | walk | norm | degraded_gold - reference_gold | 0 | N/A |
| PS | walk | norm | degraded_J - degraded_gold | 0 | N/A |
| PS | walk | norm | degraded_L - degraded_gold | 0 | N/A |
| PS | walk | axial | degraded_gold - reference_gold | 0 | N/A |
| PS | walk | axial | degraded_J - degraded_gold | 0 | N/A |
| PS | walk | axial | degraded_L - degraded_gold | 0 | N/A |
| PS | squat | norm | degraded_gold - reference_gold | 17 | 0.1542 |
| PS | squat | norm | degraded_J - degraded_gold | 17 | 0.3234 |
| PS | squat | norm | degraded_L - degraded_gold | 17 | 0.4055 |
| PS | squat | axial | degraded_gold - reference_gold | 17 | 0.1551 |
| PS | squat | axial | degraded_J - degraded_gold | 17 | 0.3196 |
| PS | squat | axial | degraded_L - degraded_gold | 17 | 0.3929 |
| DM | walk | norm | degraded_gold - reference_gold | 0 | N/A |
| DM | walk | norm | degraded_J - degraded_gold | 0 | N/A |
| DM | walk | norm | degraded_L - degraded_gold | 0 | N/A |
| DM | walk | axial | degraded_gold - reference_gold | 0 | N/A |
| DM | walk | axial | degraded_J - degraded_gold | 0 | N/A |
| DM | walk | axial | degraded_L - degraded_gold | 0 | N/A |
| DM | squat | norm | degraded_gold - reference_gold | 0 | N/A |
| DM | squat | norm | degraded_J - degraded_gold | 0 | N/A |
| DM | squat | norm | degraded_L - degraded_gold | 0 | N/A |
| DM | squat | axial | degraded_gold - reference_gold | 0 | N/A |
| DM | squat | axial | degraded_J - degraded_gold | 0 | N/A |
| DM | squat | axial | degraded_L - degraded_gold | 0 | N/A |

本轮只有 JW、PS 有可评分膝力窗口，两者参考链已出现显著幅值误差。JW 的运动学增量为负、PS 为正；负增量可能来自误差抵消，不能当作降级后准确性提高的证据。外力增量不能解释这两人的全部基线误差，但目前也无法独立拆分共收缩、肌骨适配与参考运动学的贡献。

三段增量只在相同成功支持上相减；失败、参考适配误差和缺少完整周期限制总体归因。不能把 Chain1 误差全称为“共收缩天花板”，也不能用某成功子集较小的残余替代体内负荷一致性结论。

以下只计数每个有效窗口是否同时满足预登记的七项数值界值；安装坐标系、四人覆盖及模型适配仍是独立必要条件，因此数值过线窗口不自动签发资格。

| 链 | 分量 | 有效窗口 | 数值全部过线 | 原生输出但无指标窗口 |
|---|---|---|---|---|
| Chain1 R+GRF | norm | 17 | 0 | 26 |
| Chain1 R+GRF | axial | 21 | 0 | 22 |
| Chain2 F_K+GRF | norm | 17 | 0 | 26 |
| Chain2 F_K+GRF | axial | 21 | 0 | 22 |
| Chain3 F_K+J | norm | 17 | 0 | 26 |
| Chain3 F_K+J | axial | 21 | 0 | 22 |
| Chain3 F_K+L | norm | 17 | 0 | 26 |
| Chain3 F_K+L | axial | 21 | 0 | 22 |

冻结预测器的五类约束最大违规值（法向力、摩擦锥、COP、自由矩、非活跃脚零载）另见摘要 `predictor_constraint_maxima`；接触约束成立本身不是体内膝力幅值准确的证据。

## OrthoLoad 同日基线与 L5/S1

| 患者 | VBR记录 | 测量日 | 合格同日基线 | 可评分活动 |
|---|---|---|---|---|
| wp1 | 300 | 24 | 0 | 0 |
| wp2 | 197 | 17 | 0 | 0 |
| wp3 | 25 | 8 | 0 | 0 |
| wp4 | 192 | 13 | 0 | 0 |
| wp5 | 155 | 10 | 0 | 0 |

原始分母 1,221，读取 VBR 869 条/5 人，内固定器 352 条仅保留元数据。72 个患者测量日无合格安静放松站立基线，全部同日活动不可评分。8 条标题候选因明确的深呼吸、收腹、头部活动或背靠长凳而未认证为安静基线；不从其负荷最低部分另选基线。逐日日期、活动和缺失原因完整保留于摘要 `OrthoLoad.per_day`。

| 候选 | 注释 | 未通过原因 |
|---|---|---|
| wp1_101210_1_16 | VBR; Standing; relaxed; breathing;; WP1, 51 Months PO  *  breathing deeply | documented_nonquiet_task:breathing deeply |
| wp1_101210_1_20 | VBR; Standing; relaxed; breathing;; WP1, 51 Months PO  *  breathing deeply | documented_nonquiet_task:breathing deeply |
| wp1_101210_1_22 | VBR; Standing; relaxed; breathing;; WP1, 51 Months PO  *     breathing deeply | documented_nonquiet_task:breathing deeply |
| wp1_290510_3_24 | VBR; Standing; relaxed; unsupported; WP1, 44 Months PO  *  moving head; looking up | documented_nonquiet_task:moving head |
| wp4_040610_1_95 | VBR; Standing; relaxed; breathing;; WP4, 29 Months PO  *  ;  stomach pulled in | documented_nonquiet_task:stomach pulled in |
| wp4_040610_1_97 | VBR; Standing; relaxed; breathing;; WP4, 29 Months PO  *  ; stomach pulled in | documented_nonquiet_task:stomach pulled in |
| wp4_101210_1_59 | VBR; Standing; relaxed; breathing;; WP4, 35 Months PO  *  ;  back supported by a bench;  breathing deeply | documented_nonquiet_task:breathing deeply |
| wp4_101210_1_65 | VBR; Standing; relaxed; breathing;; WP4, 35 Months PO  *  ;  back supported by a bench;  breathing deeply | documented_nonquiet_task:breathing deeply |

L5/S1 相对倍率与 Spearman ρ：**N/A**。未为缺基线的 OrthoLoad 数据构造视频姿态，未以跨日站立或最小值代替，也未把椎体置换 N 当 L5/S1 绝对真值。没有合格基线，故不额外消耗 Han/OpenCap 数据生成无法配对的 L5 排名。

## EMG：仅时序描述

同步 EMG 采用显式源时钟，去趋势、四阶 20–450 Hz 带通（仅 Nyquist 许可）、整流、四阶零相位 6 Hz 包络；不拟合电机械时延，不作力幅值金标。与原生 SO 肌群平均激活比较，每条链使用自身成功 SO 样本，因此不同链的 n 不一定相同，不能将其均值差当配对优劣。

| 人 | 链 | 肌群 | 窗口 n | 样本 n | r 均值 | 峰时差 s | 窗口相位差 |
|---|---|---|---|---|---|---|---|
| JW | Chain1 R+GRF | addmagnus | 4 | 1575 | 0.352 | 0.1960 | 0.1198 |
| JW | Chain1 R+GRF | bifem | 4 | 1575 | -0.226 | -0.0380 | 0.0236 |
| JW | Chain1 R+GRF | gmax | 4 | 1575 | 0.608 | -0.8520 | -0.1073 |
| JW | Chain1 R+GRF | gmed | 4 | 1575 | -0.314 | 0.5940 | 0.1538 |
| JW | Chain1 R+GRF | latgas | 4 | 1575 | 0.547 | -0.6820 | -0.0859 |
| JW | Chain1 R+GRF | medgas | 4 | 1575 | 0.569 | 0.3760 | 0.1689 |
| JW | Chain1 R+GRF | peronl | 4 | 1575 | -0.381 | 0.0420 | 0.1498 |
| JW | Chain1 R+GRF | rf | 4 | 1575 | -0.414 | -1.8560 | -0.3076 |
| JW | Chain1 R+GRF | sartorius | 4 | 1575 | -0.164 | -0.2680 | -0.0890 |
| JW | Chain1 R+GRF | semimem | 4 | 1575 | 0.334 | -0.2400 | -0.0833 |
| JW | Chain1 R+GRF | soleus | 4 | 1575 | -0.271 | -0.2320 | -0.3106 |
| JW | Chain1 R+GRF | tfl | 4 | 1575 | -0.396 | -0.4860 | -0.2254 |
| JW | Chain1 R+GRF | tibant | 4 | 1575 | 0.014 | -0.9980 | -0.2753 |
| JW | Chain1 R+GRF | vaslat | 4 | 1575 | 0.462 | 0.2840 | 0.1708 |
| JW | Chain1 R+GRF | vasmed | 4 | 1575 | 0.418 | 0.1160 | 0.0779 |
| JW | Chain3 F_K+J | addmagnus | 4 | 1564 | 0.224 | -0.0680 | 0.0095 |
| JW | Chain3 F_K+J | bifem | 4 | 1564 | -0.138 | -0.0360 | 0.0155 |
| JW | Chain3 F_K+J | gmax | 4 | 1564 | 0.622 | -0.7700 | -0.0949 |
| JW | Chain3 F_K+J | gmed | 4 | 1564 | -0.296 | 1.5480 | 0.3034 |
| JW | Chain3 F_K+J | latgas | 4 | 1564 | 0.383 | -0.3240 | -0.1340 |
| JW | Chain3 F_K+J | medgas | 4 | 1564 | 0.168 | -0.1880 | -0.0308 |
| JW | Chain3 F_K+J | peronl | 4 | 1564 | -0.173 | 0.4440 | 0.1155 |
| JW | Chain3 F_K+J | rf | 4 | 1564 | 0.758 | -0.0300 | -0.0086 |
| JW | Chain3 F_K+J | sartorius | 4 | 1564 | 0.181 | 0.7780 | 0.2570 |
| JW | Chain3 F_K+J | semimem | 4 | 1564 | 0.232 | -0.4040 | -0.1519 |
| JW | Chain3 F_K+J | soleus | 4 | 1564 | 0.129 | 0.0660 | -0.0635 |
| JW | Chain3 F_K+J | tfl | 4 | 1564 | -0.711 | 1.0680 | 0.1965 |
| JW | Chain3 F_K+J | tibant | 4 | 1564 | 0.761 | 0.2340 | 0.0949 |
| JW | Chain3 F_K+J | vaslat | 4 | 1564 | 0.478 | 0.3680 | 0.1837 |
| JW | Chain3 F_K+J | vasmed | 4 | 1564 | 0.444 | 0.2020 | 0.0924 |
| JW | Chain3 F_K+L | addmagnus | 4 | 1559 | 0.261 | -0.9860 | -0.1295 |
| JW | Chain3 F_K+L | bifem | 4 | 1559 | 0.119 | -0.1400 | -0.0172 |
| JW | Chain3 F_K+L | gmax | 4 | 1559 | 0.650 | -0.8220 | -0.1332 |
| JW | Chain3 F_K+L | gmed | 4 | 1559 | -0.280 | 1.5920 | 0.3121 |
| JW | Chain3 F_K+L | latgas | 4 | 1559 | 0.373 | -0.3420 | -0.1416 |
| JW | Chain3 F_K+L | medgas | 4 | 1559 | 0.068 | -0.2780 | -0.0637 |
| JW | Chain3 F_K+L | peronl | 4 | 1559 | -0.060 | 0.3380 | 0.0641 |
| JW | Chain3 F_K+L | rf | 4 | 1559 | 0.773 | -0.1360 | -0.0672 |
| JW | Chain3 F_K+L | sartorius | 4 | 1559 | 0.182 | 0.7180 | 0.2213 |
| JW | Chain3 F_K+L | semimem | 4 | 1559 | 0.261 | -0.4080 | -0.1556 |
| JW | Chain3 F_K+L | soleus | 4 | 1559 | 0.164 | 0.0580 | -0.0671 |
| JW | Chain3 F_K+L | tfl | 4 | 1559 | -0.490 | 0.0600 | 0.0331 |
| JW | Chain3 F_K+L | tibant | 4 | 1559 | 0.728 | 0.2040 | 0.0951 |
| JW | Chain3 F_K+L | vaslat | 4 | 1559 | 0.452 | 0.3520 | 0.1774 |
| JW | Chain3 F_K+L | vasmed | 4 | 1559 | 0.431 | 0.1860 | 0.0861 |
| SC | Chain1 R+GRF | addmagnus | 2 | 19 | 0.477 | -0.1560 | -0.0408 |
| SC | Chain1 R+GRF | bifem | 2 | 19 | -0.144 | -0.9000 | -0.1404 |
| SC | Chain1 R+GRF | gmax | 2 | 19 | 0.540 | 0.7360 | 0.1380 |
| SC | Chain1 R+GRF | gmed | 2 | 19 | 0.169 | -0.2840 | -0.0260 |
| SC | Chain1 R+GRF | latgas | 2 | 19 | 0.675 | -0.1440 | -0.0377 |
| SC | Chain1 R+GRF | medgas | 2 | 19 | -0.430 | 1.7760 | 0.4580 |
| SC | Chain1 R+GRF | peronl | 2 | 19 | 0.599 | -0.8080 | -0.1568 |
| SC | Chain1 R+GRF | rf | 2 | 19 | -0.229 | 0.6760 | 0.1468 |
| SC | Chain1 R+GRF | sartorius | 2 | 19 | 0.526 | -0.0640 | -0.0019 |
| SC | Chain1 R+GRF | semimem | 2 | 19 | N/A | -1.4560 | -0.2982 |
| SC | Chain1 R+GRF | soleus | 2 | 19 | -0.042 | 1.3960 | 0.3950 |
| SC | Chain1 R+GRF | tfl | 2 | 19 | 0.035 | 3.3240 | 0.7692 |
| SC | Chain1 R+GRF | tibant | 2 | 19 | -0.396 | -3.0200 | -0.6897 |
| SC | Chain1 R+GRF | vaslat | 2 | 19 | 0.744 | 0.2680 | 0.0509 |
| SC | Chain1 R+GRF | vasmed | 2 | 19 | 0.705 | 1.0920 | 0.2120 |
| SC | Chain3 F_K+J | addmagnus | 2 | 550 | 0.097 | 1.1240 | 0.2020 |
| SC | Chain3 F_K+J | bifem | 2 | 550 | -0.193 | 0.9640 | 0.1691 |
| SC | Chain3 F_K+J | gmax | 2 | 550 | 0.222 | -2.1160 | -0.3787 |
| SC | Chain3 F_K+J | gmed | 2 | 550 | 0.007 | 2.2040 | 0.3981 |
| SC | Chain3 F_K+J | latgas | 2 | 550 | 0.188 | -1.6000 | -0.2880 |
| SC | Chain3 F_K+J | medgas | 2 | 550 | 0.152 | 3.2120 | 0.5830 |
| SC | Chain3 F_K+J | peronl | 2 | 550 | -0.031 | -0.6800 | -0.1199 |
| SC | Chain3 F_K+J | rf | 2 | 550 | -0.049 | -0.8520 | -0.1642 |
| SC | Chain3 F_K+J | sartorius | 2 | 550 | 0.668 | -0.5040 | -0.0914 |
| SC | Chain3 F_K+J | semimem | 2 | 550 | 0.092 | -1.2520 | -0.2246 |
| SC | Chain3 F_K+J | soleus | 2 | 550 | 0.488 | 2.2520 | 0.4028 |
| SC | Chain3 F_K+J | tfl | 2 | 550 | -0.027 | 0.0000 | 0.0055 |
| SC | Chain3 F_K+J | tibant | 2 | 550 | 0.153 | -1.9520 | -0.3602 |
| SC | Chain3 F_K+J | vaslat | 2 | 550 | 0.641 | 0.7640 | 0.1438 |
| SC | Chain3 F_K+J | vasmed | 2 | 550 | 0.675 | 0.8240 | 0.1551 |
| SC | Chain3 F_K+L | addmagnus | 2 | 1029 | 0.097 | -0.8360 | -0.1503 |
| SC | Chain3 F_K+L | bifem | 2 | 1029 | -0.106 | -0.0680 | -0.0124 |
| SC | Chain3 F_K+L | gmax | 2 | 1029 | 0.200 | -2.0680 | -0.3709 |
| SC | Chain3 F_K+L | gmed | 2 | 1029 | -0.089 | 0.9800 | 0.1760 |
| SC | Chain3 F_K+L | latgas | 2 | 1029 | 0.055 | -0.7200 | -0.1284 |
| SC | Chain3 F_K+L | medgas | 2 | 1029 | 0.257 | 0.0200 | 0.0036 |
| SC | Chain3 F_K+L | peronl | 2 | 1029 | -0.221 | 0.8080 | 0.1452 |
| SC | Chain3 F_K+L | rf | 2 | 1029 | -0.068 | -0.5360 | -0.0967 |
| SC | Chain3 F_K+L | sartorius | 2 | 1029 | 0.853 | -0.5440 | -0.0977 |
| SC | Chain3 F_K+L | semimem | 2 | 1029 | 0.154 | -2.2040 | -0.3953 |
| SC | Chain3 F_K+L | soleus | 2 | 1029 | 0.404 | 0.1120 | 0.0201 |
| SC | Chain3 F_K+L | tfl | 2 | 1029 | 0.006 | 0.3080 | 0.0556 |
| SC | Chain3 F_K+L | tibant | 2 | 1029 | 0.186 | -1.0080 | -0.1811 |
| SC | Chain3 F_K+L | vaslat | 2 | 1029 | 0.684 | -1.2200 | -0.2188 |
| SC | Chain3 F_K+L | vasmed | 2 | 1029 | 0.750 | 0.7600 | 0.1368 |
| PS | Chain1 R+GRF | addmagnus | 17 | 557 | -0.238 | 0.0202 | 0.1434 |
| PS | Chain1 R+GRF | bifem | 17 | 557 | -0.166 | -0.0344 | -0.0718 |
| PS | Chain1 R+GRF | gmax | 17 | 557 | 0.033 | 0.0108 | 0.0003 |
| PS | Chain1 R+GRF | gmed | 17 | 557 | -0.022 | 0.0296 | 0.0269 |
| PS | Chain1 R+GRF | latgas | 17 | 557 | -0.035 | -0.0315 | -0.0624 |
| PS | Chain1 R+GRF | medgas | 17 | 557 | -0.186 | 0.0009 | -0.0006 |
| PS | Chain1 R+GRF | peronl | 17 | 557 | -0.060 | -0.0315 | -0.0537 |
| PS | Chain1 R+GRF | rf | 17 | 557 | -0.090 | -0.0132 | -0.0229 |
| PS | Chain1 R+GRF | sartorius | 17 | 557 | 0.079 | 0.0146 | 0.1343 |
| PS | Chain1 R+GRF | semimem | 17 | 557 | 0.007 | -0.0061 | -0.0476 |
| PS | Chain1 R+GRF | soleus | 17 | 557 | -0.037 | -0.0033 | -0.0195 |
| PS | Chain1 R+GRF | tfl | 17 | 557 | 0.072 | 0.0071 | -0.0092 |
| PS | Chain1 R+GRF | tibant | 17 | 557 | -0.011 | -0.0296 | -0.2145 |
| PS | Chain1 R+GRF | vaslat | 17 | 557 | 0.095 | -0.0593 | -0.1340 |
| PS | Chain1 R+GRF | vasmed | 17 | 557 | 0.180 | -0.0306 | -0.0935 |
| PS | Chain3 F_K+J | addmagnus | 17 | 518 | 0.118 | 0.0339 | 0.1121 |
| PS | Chain3 F_K+J | bifem | 17 | 518 | -0.071 | -0.0852 | -0.2948 |
| PS | Chain3 F_K+J | gmax | 17 | 518 | 0.142 | -0.0593 | -0.2686 |
| PS | Chain3 F_K+J | gmed | 17 | 518 | -0.109 | 0.0061 | -0.0374 |
| PS | Chain3 F_K+J | latgas | 17 | 518 | -0.188 | -0.0038 | -0.0121 |
| PS | Chain3 F_K+J | medgas | 17 | 518 | -0.023 | 0.0085 | 0.0153 |
| PS | Chain3 F_K+J | peronl | 17 | 518 | -0.130 | -0.0207 | -0.0052 |
| PS | Chain3 F_K+J | rf | 17 | 518 | 0.027 | 0.0085 | 0.0646 |
| PS | Chain3 F_K+J | sartorius | 17 | 518 | 0.149 | 0.0325 | 0.1453 |
| PS | Chain3 F_K+J | semimem | 17 | 518 | 0.023 | -0.0522 | -0.2319 |
| PS | Chain3 F_K+J | soleus | 17 | 518 | -0.018 | 0.0080 | 0.0304 |
| PS | Chain3 F_K+J | tfl | 17 | 518 | -0.010 | 0.0075 | 0.0056 |
| PS | Chain3 F_K+J | tibant | 17 | 518 | 0.112 | -0.0179 | -0.0585 |
| PS | Chain3 F_K+J | vaslat | 17 | 518 | 0.044 | -0.0452 | -0.0792 |
| PS | Chain3 F_K+J | vasmed | 17 | 518 | 0.153 | -0.0165 | -0.0374 |
| PS | Chain3 F_K+L | addmagnus | 17 | 505 | -0.124 | 0.0885 | 0.3404 |
| PS | Chain3 F_K+L | bifem | 17 | 505 | 0.097 | -0.0329 | -0.1322 |
| PS | Chain3 F_K+L | gmax | 17 | 505 | 0.152 | -0.0706 | -0.3222 |
| PS | Chain3 F_K+L | gmed | 17 | 505 | 0.060 | 0.0094 | -0.0709 |
| PS | Chain3 F_K+L | latgas | 17 | 505 | -0.125 | 0.0089 | -0.0053 |
| PS | Chain3 F_K+L | medgas | 17 | 505 | 0.010 | -0.0047 | -0.0569 |
| PS | Chain3 F_K+L | peronl | 17 | 505 | -0.009 | -0.0122 | -0.0622 |
| PS | Chain3 F_K+L | rf | 17 | 505 | 0.054 | -0.0075 | 0.0091 |
| PS | Chain3 F_K+L | sartorius | 17 | 505 | 0.193 | 0.0532 | 0.2195 |
| PS | Chain3 F_K+L | semimem | 17 | 505 | 0.019 | -0.0169 | -0.2003 |
| PS | Chain3 F_K+L | soleus | 17 | 505 | 0.075 | 0.0146 | -0.0286 |
| PS | Chain3 F_K+L | tfl | 17 | 505 | 0.095 | 0.0000 | -0.0430 |
| PS | Chain3 F_K+L | tibant | 17 | 505 | -0.068 | 0.0071 | 0.0246 |
| PS | Chain3 F_K+L | vaslat | 17 | 505 | 0.114 | -0.0395 | -0.0403 |
| PS | Chain3 F_K+L | vasmed | 17 | 505 | 0.258 | -0.0075 | 0.0061 |

## 回归、访问与复跑

唯一 pytest：1200 通过 = 既有 1149 + 恢复 GC 3 + 新增 48；仅 3 项 Han KX-test 跳过，不计通过。前端 21 通过（另 2 项原有可选快照测试未运行）。冻结历史科学断言未改；架构清单仅追加本轮模块，历史测试仅重定向输出和缺失路径的同 SHA 副本。

166 份 `strace -f -s 4096 -yy` 完整进程/子进程跟踪；封存 payload、Grouvel/LAAS、主树范围违规为 0；全历史跟踪中指定输出根外的写入打开为 1 次，不能签发全程零违规。路径截断与未重构 syscall 为 0。2005 份输入/来源凭据、3204 份正式结果文件复验 SHA 一致。Python 守卫同时检查打开、目录枚举、路径探测及符号链接。

日志事件：独立的肌肉参数测试首次实例化源模型时，OpenSim 默认 sink 以 O_WRONLY|O_CREAT|O_APPEND 打开安装目录 `RajagopalModel/opensim.log`。跟踪保留该一次违规；原 trace 仅记录文件 syscall，不能据此证明追加字节数为零。未删除或回写旧日志。已在进程 bootstrap、测试入口关闭默认 sink，复验源模型 SHA 不变。修复后测试另留原始跟踪；这不抹除历史违规。

历史 GC 六源测试按用户指示恢复，其原断言包含 Comp2 首条保留源样本：仅在独立回归恢复命令中按原 SHA 读取该一个样本并留例外凭据；未运行 C2 正式负荷计算，未恢复 C2 FAIL/隔离资格。OpenCap 只在获准历史校准测试中读取既定数据，生产流程没有读取其运动学。主树工作区未写入；除上述默认日志事件外，重产出、测试缓存及跟踪日志位于指定外盘。

复跑入口均通过 `scripts/run_s9_load.sh`；依次使用 `s9_load_docs.py`、`s9_load_restore_gc.py`、`s9_load_gc_sources.py`、`s9_load_raw_units.py`、`s9_load_unit_check.py`、`s9_load_gc_observe.py`、`s9_load_orthoload.py`、`s9_load_model.py`，再运行固定 pilot / `s9_load_panel.py`。登记抗混叠附录及实现哈希后，用 `s9_load_antialias_panel.py` 纠正两条 GRF 链，逐条执行 `s9_load_score.py --mode antialias`。原始协议登记锁须先存在，既有外盘文件按不可变结果处理；不要直接启动历史 runner。回归入口 `s9_load_regression.py`，前端 `s9_load_frontend.py`；全部结果关闭后，先执行 `s9_load_manifest.py --results`，再执行 `s9_load_access_audit.py --receipt access_acceptance_final.json`，最后运行 `s9_load_summary.py` 与 `s9_load_report.py`。本次历史日志违规导致最终审计返回非零，该事实保留于报告。

外盘完整证据：[/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261130_s9_load_gc_orthoload](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261130_s9_load_gc_orthoload)。轻量摘要保留完整四人/动作/链分母、136 行候选、72 个患者日、对照指标及来源哈希索引。
