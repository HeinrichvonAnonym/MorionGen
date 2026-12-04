# OSIM 对齐 A 阶段：实现、反例与未完成项

2026-11-25；工作树 `/home/heinrich/MorionGen-k5-actor-prior`。

按“冻结旧版 → A 独立验收 → k2_0 B/C → 正式入口”的顺序，本轮先验证现有模型和映射能否作为新版起点。**旧版冻结完成；A 尚未通过，整体实施方案未完成；k2_0 与正式 EvalKit 接入均未启动。**

本轮实验使用原始 BVH、原生 OSIM 和既有真实基线样例，不以 K 拟合出的姿态作为 A 参考。只使用已有开发曝光材料和合成的已知状态探针，没有使用新的盲验动作。完整机器入口为 [stage_index.json](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261125_osim_alignment/stage_index.json)。

| 交付项 | 当前状态与实际边界 |
|---|---|
| 旧版冻结 | 完成；资产读取与一条 496 帧旧登记路线复现通过，旧失败原值保留 |
| A 校验代码 | 已实现固定局部变换、平移/旋转测地误差、逐姿态组检查、关节相对变换和已知微扰响应；含登记、身份检查、代码留档和缺项拒绝门 |
| A 对象盘点 | 27 个旧模型候选、13 类金标来源、8 个实际基线样例；全部金标演员清单与逐演员配对仍未完成，不能把这份候选盘点当作全量覆盖 |
| 演员共同模型、金标映射、真实基线映射 | 尚未建立并通过新的独立验收，正式 A 证书为 0 |
| k2_0 主备实现、B/C、独立 K 验收 | 未启动；一主一备、limit 与头胸规则目前仅登记在新协议中，不能称为运行实现已完成 |
| 正式 EvalKit 接入 | 未实施；原入口行为未改动 |

**现有 BVH 肩点对应被原始数据证伪。** XML 检查确认旧 OSIM 的 `acromial_l/r` 是 torso 上的固定点；原始 BVH 的 `LeftArm/RightArm` 距离却随姿态变化。直接从原始压缩包重新执行源 FK，82 个窗口都与已有 R 缓存一致，82 个窗口都违反当前声明的固定点关系，没有通过删除窗口缩小分母。

这项反例不需要求解 q。若模型固定点距为 L、源点距为 w(t)，至少一个端点的误差不小于 `|w(t)−L|/2`。即使允许重新选取最优常量 L，整窗最大端点误差仍至少为 `(max(w)−min(w))/4`。

| 窗口 | 当前模型的端点误差下界 | 允许最优固定肩宽后的下界 |
|---|---:|---:|
| 000 | 1.923 mm | 0.656 mm |
| 019（旧 K 成功样例） | 0.323 mm | 0.0275 mm |
| 028 | 8.647 mm | 0.412 mm |
| 046 | 1.095 mm | 0.103 mm |

这仅证伪**当前声明的肩点对应及固定锚点假设**，并说明只重调固定肩宽不足以消除漂移；没有排除具有独立语义依据的新映射或含肩带的新模型。它不证明 mocap 贴点不标准、不证明原始运动已通过新 limit，也不证明旧足部 5° 失败全部由肩部引起。

本项确定性诊断预登记了 float64、4096 次运算、100 m 坐标上界的工程预算，平移预算约 `1.5753e−10 m`。它检查序列化表征声明的一致性，不代表真实人体测量精度；正式跨表征资格仍需各自的浮点、序列化、量化误差界，实测源仍需独立测量不确定性。没有把毫米级结构残差加入数值容差，也没有使用 K 的 5 cm/5°。

**同一 Han 自然人的不同分片并不是同一个固定模型。** 复核既有审计中的 18 个原生模型，按 4 个自然受试者合并后，各人的同名关节局部偏置最大两两差异为：s001 65.908 mm、s002 45.521 mm、s004 47.826 mm、s006 28.930 mm。这是供应模型参数不一致的证据，不是实际人体骨长变化的证据，也没有选其中任何一个充当解剖真值。旧 `han/subject/splitN` 身份和按 trial rig 生成映射的规则，不能直接满足新契约。

**原生模型复制本身在共同坐标域内通过了有限检查。** 8 对原生/旧演员 OSIM，每对检查 59 个已知状态、66 个 body/关节框架，以及 58 个微扰响应。最大平移差约 `2.255e−16 m`，旋转差为 0。这将“模型复制出错”与“不同分片共同模型尚未建立”分开。原生锁定而金标已批准解锁的距下/MTP 共四坐标在此检查中保持原生锁定值；新增运动域仍未由此获得资格。此检查没有独立验证人体解剖、跨动作演员标定或新 ROM 映射。

27 个候选模型的 BodySet 均没有独立 head body；旧头颈外部计算链尚未变成共同 OSIM 内的一部分。现有金标 ROM 签认覆盖肩、髋、膝、踝、距下和 MTP，没有给出新增肩带/头颈关节的完整坐标与限位映射。可以重构模型，但不能仅添加自由度、从动作极值设范围后宣布满足原批准 limit。

8 个真实基线样例都由实际读取器成功加载，补充原生文件的身份也纳入登记；这只证明读取链可用。真实体型、原生资产 FK、跨姿态恒定映射、原演员/虚拟演员兼容性尚未验收。13 类金标源也只完成来源与潜在观测能力登记，不能将二维/局部来源提升成完整 SE(3)，不能将缺少误差界写成通过。

**迭代与验证记录完整保留。** v1 给出 BVH 固定点反例；v2 增加自然演员一致性及原生复制检查，后者因旧原生锁定/金标解锁的契约差别在执行前退出；v3 将该有限检查明确限定为两者共同坐标域，并将新增运动域单列为未验证。三轮的代码、配置、结果和诊断退出证据都保留，A 的必验对象没有减少。当前预检还要求全量演员名册、基线演员配对和独立验收清单，避免仅给已有 27 个旧模型盖章便误放行。

25 项单元测试通过，覆盖已知变换、错误轴/零位/体型、逐姿态漂移、单帧异常、缺姿态组、缺旋转、K 参考禁用、演员身份错误、资产变更、空门/缺对象和禁止覆写。标定工具支持按 recording 等权，避免长动作压倒短动作。这些测试验证校验器行为，不替代真实数据 A 验收。

[数据使用历史](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261125_osim_alignment/data_use_history.json) 保留了 BVH 82 窗口、Han 七人历史开发曝光、Andy 75 条和 Television 旧测试已被使用的事实。本轮新的标定集合和独立验收集合均未完成登记，不能沿用旧“留出”名称宣称盲验。

开发纪律核对见 [discipline_verification.json](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261125_osim_alignment/discipline_verification.json)：旧代码/配置/计划文件与冻结时一致，原已跟踪差异保持原样；新增实现都在 K5 工作树。`plans/` 未编辑；主树 X 工作未纳入修改；实验前后核对了 312 个代码/配置/输入身份及环境，运行期间未修改这些依赖。

**下一步必须先解决 A 的对象与证据缺口。** 先建立自然演员身份下的多动作共同标定，核对肩带、胸、颈、头的部位语义并建立相应 OSIM 结构及 ROM 映射，再冻结金标源和各真实基线的映射。实测源需要有可追溯的不确定性；确定性表征需要自己的数值预算。随后登记未参与这轮开发的验收记录及姿态覆盖。当前没有依据把分片模型平均一下、把模板身体换成金标骨架，或放宽 A 容差来签发证书。在这些前提满足之前，不能启动 k2_0。

可运行入口：[osim_alignment.py](/home/heinrich/MorionGen-k5-actor-prior/python/scripts/osim_alignment.py)。实现：[alignment](/home/heinrich/MorionGen-k5-actor-prior/utils/motiogen/evalkit/alignment)。协议：[protocol_v3.json](/home/heinrich/MorionGen-k5-actor-prior/config/evalkit_osim_alignment_v1/protocol_v3.json)。证据：[preflight_v3.json](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261125_osim_alignment/preflight_v3.json)；失败账本：[failure_ledger.json](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261125_osim_alignment/failure_ledger.json)。

在工作树中用已登记的 OpenSim 环境执行 `register --output <新的登记路径>`，再执行 `run --registration <登记路径> --output <新的结果路径>`。设置 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`，解释器为 `/home/heinrich/.local/share/opensim-api/bin/python -B`。所有路径输出位于 `develop_logs/test_runs`。当前运行返回码 2 表示 A 未获资格；不会静默启动 K，也不会覆写旧实验。
