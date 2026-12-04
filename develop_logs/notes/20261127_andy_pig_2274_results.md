# Andy 光学 PiG 17 段追踪模型：2274 实施与对比报告

本轮要检验的是：按已确认的 PiG 追踪骨段树建立固定演员模型，是否能摆脱拼接肌骨模型的复杂度，并改善完整动作的收敛、速度和重构。只运行原 2274 的两条登记标定动作与 13 条非标定动作。

结论：17 段 / 54 个存储坐标 / 42 个固定附着点＋辅助 RBAK 已落地，全部 15 条动作完成。最新版本标定达到预登记的参数稳定条件；17 个部位的合并 P95 均低于旧版，完整运行约 2.53 分钟。头胸残差、未收敛帧及最大误差仍需面对；这不是 A 验收通过，也不是独立骨内解剖或临床角真值。

## 同分母比较

13 条非标定动作，共 171,630 帧、6,815,578 个共同可靠点。两版使用同一原始时钟与可靠性掩码；新旧结果均保留未收敛帧。旧求解目标含 43 点，新目标按已批准语义含 42 点；本表只对共同 42 点评分，不宣称两版优化目标完全相同，也不把总体改善分解归因。旧 43 点报告未修改。

| 指标 | 旧拼接模型，共同42点 | 当前PiG追踪模型 |
|---|---:|---:|
| 中位误差 | 9.573 mm | 4.672 mm |
| P95 | 35.954 mm | 16.142 mm |
| P99 | 69.183 mm | 29.654 mm |
| RMS | 18.143 mm | 8.447 mm |
| 最大点误差 | 224.498 mm | 307.410 mm |
| 数值收敛帧 | 147,755 / 171,630 (86.09%) | 169,709 / 171,630 (98.88%) |
| 预算内未收敛帧 | 23,875 | 1,921 |
| 标定＋完整15条运行 | 1815.70 s | 151.54 s |

数值收敛只表示触发已登记停止条件，不能代替残差或 ROM 验收。当前最大误差反而大于旧版；仅收敛帧的最大误差也有 221.242 mm，不能用合并 P95 隐藏尾部问题。四个 CPU 工作进程、数值库单线程；未使用 GPU。

## 分部位结果

旧结果按当前部位的相同标记字段重新分组，原报告保持原值。最差动作按该动作可靠点计算，未用整体均值遮盖。

| 部位 | 旧版合并P95 mm | 当前合并P95 mm | 当前最差动作P95 mm |
|---|---:|---:|---:|
| Pelvis | 40.909 | 15.118 | 33.063 |
| Thorax | 42.890 | 25.110 | 32.099 |
| Head | 37.655 | 31.201 | 47.061 |
| LClavicle | 33.355 | 15.299 | 20.282 |
| LUpperArm | 40.745 | 12.647 | 13.796 |
| LForearm | 11.972 | 7.607 | 8.430 |
| LHand | 12.632 | 5.840 | 6.322 |
| RClavicle | 42.452 | 16.671 | 22.313 |
| RUpperArm | 31.719 | 9.525 | 11.201 |
| RForearm | 23.830 | 14.894 | 18.059 |
| RHand | 16.096 | 9.762 | 12.775 |
| LThigh | 36.032 | 16.867 | 20.278 |
| LShank | 28.977 | 10.177 | 11.993 |
| LFoot | 56.477 | 7.273 | 8.785 |
| RThigh | 40.633 | 16.632 | 19.011 |
| RShank | 39.581 | 11.371 | 12.858 |
| RFoot | 22.117 | 8.206 | 9.953 |

## 点距、缺失与可观测性

原始43字段在非标定动作中共7,380,090个点样本，其中可靠6,986,972；42个建模字段共7,208,460个样本，可靠6,815,578。RBAK辅助字段171,630个样本，可靠171,394；全部保留原始数据和质量统计。原有清洗标为缺失376,610、跳变16,508；修复14,234个样本，但修复值在本轮标定与重构评分中的数量都是0。

头带六对原始点距：各对最差动作内的距中位数偏差P95为2.93–10.22 mm；跨动作点距中位数的最大跨度为25.75 mm（RFHD/LBHD）。这些是原始位置的距离，和OSIM关节中心选择无关；尚不能据此区分贴点/头带变化、STA和剩余采集误差，也不据此自动除名。

补充报告对每个固定身体段计算 |原始点距−冻结局部点距|/2。它是每帧最大点误差的数学下界，不是传感器噪声界，也不是整体误差的因果分解。头部该下界的P95为9.47 mm，而实际每帧最大头点误差的P95为42.88 mm；两者不可相减来声称某原因的贡献，剩余误差不能全部推给软组织形变。

单点肩带、手只登记相应位置/构造方向；两点上臂、大腿、小腿不宣称独立轴向旋转。前臂采用肘腕与腕双点的追踪框架，不冒充经典PiG临床Radius框架。所有部位逐帧可用标记数量直方图都在映射/报告中。

## 模型、标定和数值证据

从Andy体测、PiG标记语义和两条光学校准动作建立此模型；不是数据包自带的已标定骨架。腿长、校准inter-ASIS、肩偏移、膝踝肘腕宽度、手厚和6.25 mm标记球半径进入初始化。单一双侧体测值显式共享，不将hip_width冒充inter-ASIS。

胸廓及头部连接先用两条标定动作的原始可靠追踪框架估计固定锚点，动作等权；两项均数值满秩，但这不证明骨内解剖真值。C7属于胸廓标记，源框架原点与关节锚点分别记录。然后在整条固定树上联合标定偏移和42个局部附着点，非标定动作不能更改几何或附着。

26轮后最大固定偏移更新0.066 mm、最大局部点更新0.091 mm，均小于事先登记0.1 mm的参数稳定条件。此条件是优化停止条件，不是A精度门槛。

通过公共FixedSkeleton编译器生成OSIM；实际XML审计17个身体、17个CustomJoint、54个坐标、42个Marker、0个约束、0个Force。唯一平移在根部。完整逐帧OSIM导出回读与求解树的点位置最大差6.044e-15 m，旋转矩阵元素最大差1.432e-14；均满足先冻结的1e-10数值界。惯性参数是公共编译器占位值，无载荷资格。

## ROM与资格边界

肩、髋使用已有公共解剖特征和冻结ROM集合；肩部明确取上臂相对胸廓，不用其直接父节点肩带。只有ROM集合资产被读取，没有导入Rajagopal/MASI的身体、关节函数、肌肉或耦合。

当前拟合状态在集合外的帧数：左/右肩5/0，左/右髋1608/1057。左/右髋扭转未定义92819/109294帧，不能补造扭转观测。这是IK推断状态的检查，不是独立证实原始动作越界，不以此删除窗口。

完整ROM资格仍缺：有符号膝肘解剖零位与轴、头颈、腕、单足段踝的完整解释。单足段没有独立距下/MTP观测；不继承旧同名角的资格。经典PiG临床角尚未作为派生产品实现。工程验收阈值仍待用户根据分布确认。A、K、X/KX和载荷有效性均未授予，k2_0未启动。

## 迭代与开发纪律

- 第一轮135.45秒，标定30轮尚不稳定；发现稀疏观测下全局截短步长导致错误cost-converged。该帧梯度仍达3.276，作为实现失败留档。
- 第二轮修正每关节阻尼/步长与可信停止条件，49轮达到稳定；头胸残差促使核查源框架与关节锚点的区别。
- 第三轮仅修改标定初始化，复用相同整链求解器，26轮稳定。三轮完整结果均保留，没有候选排名或逐帧拼接选择器。
- 所有记录具有历史开发曝光；三轮进一步使用已登记，不称为盲验。验证动作未用于固定参数数值标定，但方法依据开发结果调整，不能将此报告称作独立验收。
- K5专用工作树、登记OpenSim环境、CPU；运行期间依赖哈希冻结并在结束时复核。plans与主树X未编辑，未扩跑其余12人。13人/195条清洗及909异常账本保留。
- 旧拼接模型与结果共100个文件哈希复核不变。29项针对性Python测试、9项页面刷新/导航测试通过；页面CSS及静态布局与本轮前逐字相同，保留点击跳转和30秒刷新，数据及证据HTTP接口已检查。浏览器控制被Work设置禁用，因此没有声称进行截图视觉验收。
- 阶段提交：ada45d5（契约）；1e62d67（公共实现）；d2bbd7b（同分母报告/数值修正）；a1b7b7f（源框架与锚点分离）；本报告与当前登记随后单独提交。

下一步应先审阅头胸和尾部误差、观测覆盖与ROM缺口，确认合理工程验收口径后再安排后续动作；本轮不自行设置阈值或扩大演员范围。

## 可复核文件

- [批准配置](/home/heinrich/MorionGen-k5-actor-prior/config/evalkit_osim_alignment_v1/andy_optical_pig_v3.json)
- [冻结模型](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_andy_pig_kinematic/actor_2274_v3/andy_2274/calibration/actor.osim)
- [标定及参数来源](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_andy_pig_kinematic/actor_2274_v3/andy_2274/calibration/calibration.json)
- [映射](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_andy_pig_kinematic/published_2274_v3/andy_2274/mapping.json)
- [全指标与逐动作证据](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_andy_pig_kinematic/published_2274_v3/andy_2274/summary.json)
- [共同42点对比](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_andy_pig_kinematic/published_2274_v3/andy_2274/common_42_comparison.json)
- [原始点距连接诊断](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_andy_pig_kinematic/calibration_joint_anchor_diagnostic.json)
- [旧结果冻结索引](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_andy_pig_kinematic/frozen_previous.json)
- [当前对象登记](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_andy_pig_kinematic/objects_v2/requirements.json)
- [历史资产复核](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_andy_pig_kinematic/delivery_verification.json)

定义依据：[Vicon PiG参考指南](https://help.vicon.com/download/attachments/673091964/Plug-in%20Gait%20Reference%20Guide.pdf)与[所需体测](https://www.vicon.com/support/faqs/what-are-the-required-subject-measurements-for-plug-in-gait/)。弦法以[pyCGM公开参考例](https://github.com/cadop/pyCGM/blob/master/pyCGM_Single/pyCGM.py)检查符号/数值；未引入新的外部库。
