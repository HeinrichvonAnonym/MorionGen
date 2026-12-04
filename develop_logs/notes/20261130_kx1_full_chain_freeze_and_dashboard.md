# KX1：全链冻结、KX2 待签发协议与统一看板

本轮仅核验、绑定既有证据；Phase A / S6 / S7 / S8 / X3 / X4 / X5 科学重算均为 **0**。所有留出数据继续封存，KX2 尚未获得执行授权。

冻结清单 SHA-256：`45bfea62b4b16e491b062e43755ec1cfbb58f5c6fd371205301036b416c2f617`。
KX2 协议 SHA-256：`bfc723e5beb59e6e7bc2b3366a57082e3eb0fc290a94605ad439e2d9a5aa5565`。

直接复验 **946** 项：789 项 Git 绑定、157 项冻结凭据/模型资产；35 个模型定义（16 Dev M_K、4 Han M_K、4 M_X、6 OpenCap 确认模型、5 GC 负荷代理模型）。原始 C3D、NPZ 与轨迹仅通过既有哈希凭据传递绑定，本轮没有重新打开或重哈希这些 payload；未递归跟随留出演员凭据。

| 阶段 | 验收提交 | 既有证据 SHA-256（前 16 位） | 冻结结论/范围 |
|---|---|---|---|
| A_BVH | `54325f1f` | `84a5eaad2d2b1fb4` | BVH 16/16 scoped A |
| A_Andy | `5af3fb8a` | `9f81c04e8b8a2ae8` | Andy 9/10；5124 保留 FAIL |
| A_OpenCap | `87ad256f` | `e0d001146af4b3af` | OpenCap 6/7；6 是通过人数 |
| A_Han | `181e1adb` | `9130e855df37feab` | Han 7/7 历史 scoped A；本轮不打开 KX-test |
| A_GC | `a5364669` | `5d0f96ceada42e47` | GC 下肢 7 段 5/6；C2 FAIL |
| S6_16dev | `caa0b526` | `19751cd85dff3ab6` | S6 v3.3 16/16 Dev；9 Held-Out 封存 |
| S7_v2 | `f02211c1` | `4c4e12c758b44f83` | S7-v2 Arm C 六旋转 F−R_K 1.00 mm；B/C 零 ≥10 kN 告警 |
| S8_prep | `26fd9873` | `8f965315470df66e` | Han KX-dev 4 人冻结 |
| S8_stress | `73a617ca` | `91ec2e90db2769fe` | 256 路压测；C 六旋转足底高度 3.93 mm / 位置 8.33 mm；C 零告警，B 保留 12 告警 |
| X3 | `bcff4e50` | `3176d9f23d617e17` | X3 五门禁、四分流、单跳 M_X 与闭合账本完成 |
| X4_1 | `ce86a76b` | `0db2cf9ec6daea2a` | X4.1 闭合 v2；step 属非平地道具 |
| X4_v2 | `521a797d` | `270fa1894967c4b6` | 需求先做 10 Hz 匹配滤波；保留历史 L 传播数字 |
| X4_v3 | `2cd76632` | `b2f7c210092c1d81` | 内接偏置锥；官方 CV 无有限赢家的结论保留 |
| X4_2 | `7d816ebe` | `b5f3295943bd6dcd` | OpenCap 独立实验室确认；J 主力优先，非全指标合格赢家 |
| X5 | `45aff891` | `7709ef508a0f6116` | 负荷定档为 evalkit 代理测得量；未获真实负荷资格 |

全部完整 SHA 与 Git commit、代码/配置列表和逐模型绑定见冻结清单。历史阶段提交的证据与 45aff891 最终执行依赖分别绑定；不改写原有 v1/v2/v3 文件及冻结模型。

| 业务线 | 最终措辞 | 必须保留的限制 |
|---|---|---|
| 物理 Q1/Q2 | 双实验室真人测力台支撑的开发/确认证据；J 主力优先，L 历史对照 | Han 2000 Hz 五板；OpenCap 6/7 是通过人数（subject3/4/5/9/10/11）。双支撑六维零空间；恒定穿地靠几何；DJ 受 10 Hz 带宽限制；未获得严格全指标资格。 |
| 负荷 Q3 | **基于标准 Rajagopal2023 模型的 evalkit 代理测得量** | JW 单条深蹲共同成功样本轴向 r=0.93–0.96，不代表幅度准确；GC 七试次中仅两记录/2,043 样本可评分；OrthoLoad 72 患者日、0 合格同日安静站立基线，ρ 不可评分。 |
| 工效 Q3 | 架构②六旋转原生无截断角度读法；两位置表示 excluded | 自动角度/公式/FK 验证与人工专家 RULA/REBA 打分验证有明确缺口；不授予解剖骨真值。 |

**PHC/UHC 已彻底移出人体物理裁判路线。** 方块/胶囊碰撞几何、质量惯量、关节/接触与控制奖励均是模拟假设，策略稳定或无穿透不能替代真人牛顿—欧拉闭合与实测力台。
负荷误差分三段披露：reference+gold 的基础模型/测量适配；degraded+gold 的 K 增量；degraded+J/L 的外力增量。增量不构成因果识别，不能把全部基础误差归于共收缩或 X_pred。

看板对两个易混淆口径作了显式说明：S8 的 **3.93 mm 是站立足底高度 RMS**，相应 F−R_K 位置 RMS 为 **8.33 mm**；C 零 10 kN 告警，但 B 的 12 条告警不抹除。J 是用户在 X4.2 后确定的研究优先内核，保留 Han v3 官方 CV 无有限赢家及 OpenCap 严格通过数为 0。v2 的 0.0211/0.0177 BW 是历史 **L** 传播结果，不转称 J 结果。

| 已有证据指标 | 数值 | 分母/口径 |
|---|---|---|
| S7_C_rotation_F_minus_RK | 1.00467 mm | 16 演员、192 路；演员中位聚合，非全帧池化 |
| S7_C_rotation_alerts | 0 routes | Arm C 六旋转；≥10 kN |
| S8_C_rotation_sole_height | 3.93381 mm | 4 演员、96 路；62,084 有效足高值；相对 R_A |
| S8_C_rotation_F_minus_RK | 8.32795 mm | 4 演员、96 路；1,693,170 有效位置值 |
| OpenCap_walking_closure | 0.096781 BW | 原试次等权均值；10 Hz；n=18 |
| OpenCap_squats_closure | 0.0522508 BW | 原试次等权均值；10 Hz；n=6 |
| OpenCap_DJ_closure | 0.686671 BW | 原试次等权均值；10 Hz；n=36 |
| OpenCap_legacy_0_foot_force_vector_rmse_bw | 0.269783 BW | 94 原试次；有效记录 n=94；缺失保留 |
| OpenCap_legacy_0_foot_cop_planar_rmse_m | 0.0679707 m | 94 原试次；有效记录 n=79；缺失保留 |
| OpenCap_minimum_joint_moment_temporal_0.0001_foot_force_vector_rmse_bw | 0.262552 BW | 94 原试次；有效记录 n=94；缺失保留 |
| OpenCap_minimum_joint_moment_temporal_0.0001_foot_cop_planar_rmse_m | 0.0745961 m | 94 原试次；有效记录 n=79；缺失保留 |
| JW_squat_reference_gold_pearson_r | 0.955921 r | JW 单条深蹲，四链共同成功样本；轴向代理 |
| JW_squat_reference_gold_rmse_bw | 3.56815 BW | JW 单条深蹲，四链共同成功样本；轴向代理 |
| JW_squat_degraded_gold_pearson_r | 0.964116 r | JW 单条深蹲，四链共同成功样本；轴向代理 |
| JW_squat_degraded_gold_rmse_bw | 2.7261 BW | JW 单条深蹲，四链共同成功样本；轴向代理 |
| JW_squat_degraded_J_pearson_r | 0.934652 r | JW 单条深蹲，四链共同成功样本；轴向代理 |
| JW_squat_degraded_J_rmse_bw | 3.11741 BW | JW 单条深蹲，四链共同成功样本；轴向代理 |
| JW_squat_degraded_L_pearson_r | 0.931359 r | JW 单条深蹲，四链共同成功样本；轴向代理 |
| JW_squat_degraded_L_rmse_bw | 3.06441 BW | JW 单条深蹲，四链共同成功样本；轴向代理 |
| Ortho_patient_days | 72 count | 869 VBR / 1,221 元记录；352 fixator 未使用 |
| Ortho_qualified_baselines | 0 count | 869 VBR / 1,221 元记录；352 fixator 未使用 |
| Ortho_scorable | 0 count | 869 VBR / 1,221 元记录；352 fixator 未使用 |

KX2 事前协议已固定：
- Track A：9 位 K Held-Out，S6 v3.3 g1_locked_causal 与断口复位，一次性投影后冻结；S7-v2 Arm B/C × 8 固定退化，输出 F−R_K、足高、双时钟 ≥10 kN、FK 往返及失败/收敛分母。
- Track B：Han s003/s005/s007，M_K 与单跳 M_X、五力门禁/四分流、闭合 v2、J/L、三链传播及 ±2/3/5 cm 缺陷 A/B 表。Table 2 质量独立固定，绝不由 GRF 反标。
- 全部 FAIL 与缺测原样保留；不得按盲测误差改参数、改阈值或换样本。Benchmark 8 基线留出任务行在 KX2 后仍封存；Grouvel/LAAS 仍封存。
- 只有用户明确签署清单与协议 SHA 后才能另起 KX2。K heldout/ Han KX-test 有历史 Phase A 准入元数据，此处“盲测”指未用于相应 K/KX 开发，不声称历史从未接触过任何 Phase A 元信息。

回归：**1249/1249 唯一 pytest 身份最终通过**（原有 1,200 + 新增 49）；3 项 Han 封存测试明确跳过，不计通过。**25/25 前端测试**（原有 21 + 新增 4）；另 2 项可选旧实时快照测试未运行。防篡改覆盖配置/清单/协议/摘要的同尺寸同 mtime 改写、失败共享与恢复、注册证据链接及刷新失效后的撤权。

尝试账本保留：首次新增夹具复制摘要时因文件名含 s005 被守卫提前拒绝（41 通过、8 错误），后改用中性别名；长套件加载了扩充确认模型清单前的校验器，保留 7 项新增测试失败，新进程完整 49 项复验全部通过。1,200 项原有科学断言全部通过，未弱化。正式验收以唯一测试身份合并，不累加重复通过数。

访问验收：35 份已完成跟踪（含失败尝试），`strace -f -s 4096 -yy`；封存访问 0、生产原始 payload 访问 0、主树范围违规 0、指定输出根外写入 0、共享演员根枚举 0、路径截断 0、未闭合系统调用 0。运行/测试产物与缓存均在指定外盘。最终工具侧只解析已闭合跟踪文本，补验最后审计进程本身；35 份全部纳入，无进行中跟踪被略去，不探测日志中记录的目标路径。

历史 X5 的安装目录 opensim.log write-open 事件仍在原证据中完整保留，不被重写为“历史全程零违规”。KX1 从 bootstrap 禁用默认 sink，新运行没有该事件。源码编辑与最终 Git 提交是本轮授权开发操作，不属于计算产物写入；主树 WIP 未触碰。
版本化看板复用原刷新合并/HTTP 架构，v1 配置与旧入口保留，8768 进程未触碰；离线验收，新入口默认 8879。只读 SHA 锁定的紧凑 JSON，不跟随模型/数组引用；证据错误时撤销 ✓、0 READS 声明及旧证据链接，开盒授权始终关闭。
冻结构建已独立重放一次，946 项清单与资产集合 SHA 完全相同。复跑使用固定 BASE 的 Git 树清单，不因后续 KX1 新文件进入 Git 而改变冻结对象；为 --build 指定新的外盘子目录即可保留旧证据。

**最终状态：`force_eligible=false`、`X_qualified=false`；KX2 待用户签字，Benchmark 继续封存。**

终端闭合审计凭据：`/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261130_kx1_full_chain_freeze_and_dashboard/access_acceptance_closed_terminal.json`，SHA-256 `f03874be97f7b2c8494786de596667b6ebb12fa9a9cbdcaee3bcc6b389232903`。摘要保留 31 份中间验收切面并追加 35 份闭合尾验；所有科学数字与测试身份保持不变。
