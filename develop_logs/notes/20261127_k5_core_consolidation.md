# Step 1.5：复用内核收整交接

本轮验证的是：增加跨来源入口后，冻结模型、原始分母、数值公式、工程门禁和披露是否保持等价。**已完成；没有执行 Step 2，没有重跑 Andy IK、重标定或改变来源处置。** 新增 22 项回归、既有 24 项 Python 门禁、当前实时页面 13 项测试全部通过。

**交付入口。** [机器架构清单](/home/heinrich/MorionGen-k5-actor-prior/config/evalkit_osim_alignment_v1/active_architecture_v1.json) 覆盖原有 119 个 Python 文件＋1 个 HTML、6 个新增核心文件，以及全部 197 份配置（含本轮清单）。分类为 33 项 `active_core`、39 项 `source_adapter`、251 项 `frozen_historical`；分类包含配置，不能误读成模块数。[调用顺序与边界](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/notes/20261127_k5_core_architecture.md) 列明 Step 2 标准接法。

| 核心公共入口 | 已固化能力 |
|---|---|
| `alignment.core.osim_compiler.compile_model / check_native_fk` | 共用 FixedSkeleton 编译、零耦合审计、哈希回执与原生 FK 回读；来源显式声明世界向上轴及偏移坐标系。 |
| `alignment.core.optical_prescreen.scan_dataset / mask_motion` | IK 前完整名单预筛，跨动作点距/标定冲突/动作内偏差、左右方向与日期/序列证据；0 修复点用于标定和评分，100 ms 修复与长异常保护分离。 |
| `alignment.core.fixed_tree_solver.solve` | 原 ReviewedFixedTreeIK、末次梯度复检、100 ms 因果初始化、120 步预算；任意来源段名/标记绑定，缺测及失败帧保留。 |
| `alignment.core.certification.validate_binding / optical_scopes / optical_checks / issue` | 原公共公式与批准 ROM、显式可观测性、保留全集/非标定双门禁、披露及统一 evaluation/gate/certificate；FAIL 不发通过证书。 |

上述模块完整前缀均为 `motiogen.evalkit`。新光学源的顺序为：**来源语义/时钟/完整名单 → 标定检测器与纯源预筛 → 固定骨架和标记绑定 → 编译/原生回读 → 确定性 IK → 公式/可观测性/双口径门禁 → closure 看板索引**。真实基线通过自身读取/FK 适配器进入公共编译与发证；二维、局部或无光学标记的输入不冒充完整光学观测。没有在本轮执行这些新来源。

**发现并处理的工程问题。** 旧发证跑批经统计/I/O 导入旧 `optical_pipeline`，不能直接作为新核心依赖。新代码复用现有数值底层，只隔离小段纯统计、门禁和布局计算；直接及传递依赖守卫均通过。旧点簇 `optical_actor / optical_cluster_mapping / optical_rigid / optical_pipeline`、MASI `optical_articulated* / optical_prior_composition` 及其他历史跑批逐项冻结，原文件未动。看板仍有封存的历史展示依赖，仅允许现有 closure 入口读取；它不是新核心依赖的例外许可。

唯一活跃看板登记为 `config/evalkit_osim_alignment_v1/dashboard_closure_v1.json` 与 `python/scripts/osim_alignment_dashboard_closure.py`；旧 `dashboard_v1.json` 仅在新清单中标为 `frozen_legacy`。实际服务首页、数据接口均返回 200，30 秒刷新和原导航的 13 项测试通过，没有改页面内容或结构。

**冻结样例实测。** 从冻结残差数组重新汇总，不以动作分位数平均；重新检查全部原始掩码与逐帧可观测秩，运行已知状态/微扰，另做原生回读。

| 样例 | 全集／非标定动作 | 新核心判定 | 与 Step 1b 比较 |
|---|---:|---|---|
| Andy 2274 | 15／13 | PASS | 双口径指标、公式探针、2 项头部披露一致。 |
| Andy 5124 | 15／13 | FAIL | 两口径 RMS/P95 共 4 项失败及 5 项披露一致；没有源除名或通过证书。 |
| Andy 5319 | 14／12 | PASS | S2T2 隔离不变；1 项阈值披露及既有左大腿来源线索保留。 |
| BVH AirplaneRiveting/S01 | 原 9 条来源证据 | PASS | 公式、范围绑定和证书门禁一致，保留原覆盖边界。 |

重新汇总的指标、公式探针及披露数值与冻结版本差为 0；所有等价性断言使用绝对差 ≤1e-12。公式误差最大 **1.14e-13°**，换基不变性误差最大 **2.84e-13°**。另对 3 位 Andy 各一条完整原轨迹（合计 43,530 帧）、BVH 一条动作原登记的 64 帧运行原生回读：最大位置差 **1.90e-15 m**，与各旧记录最大误差的差不超过 **3.34e-14 m**。其余动作的全帧证据按哈希复用；BVH 仍是全帧几何＋登记 FK 采样，未改称全帧原生回读。

**纯源预筛实测。** 13 人／195 条／2,621,445 帧全覆盖。原点距中位数、动作内偏差 P95 与左右方向计数和冻结诊断相符；没有用 IK 残差生成掩码。

| 原始证据 | 新核心复现 |
|---|---|
| 2193 右大腿跨动作布局 | 点距中位跨度 181.62 mm。 |
| 8524 左大腿布局及标定冲突 | 跨动作跨度 217.14 mm，两条标定中位点距差 210.89 mm。 |
| 909 跨日期布局 | 两日期保留；头部最大点对跨度 43.15 mm，左大腿跨度 28.28 mm。 |
| 5319/S2T2 | 8,760 个可靠帧全部后侧相对前侧左右方向反向，其余 14 条为 0。 |

以上是证据复现，不是新自动处置规则。2274/S1T2、5124/S4T4、5319/S2T2 的原始质量掩码、长异常保护和修复掩码逐项复现相同；修复坐标也相同。没有原始可靠点被修复值替代。

**验证范围与保全。** 最终代码 `4c64e1b` 的 22 项新增测试用时 115.50 秒；旧 24 项测试、实服 13 项测试通过。登记环境为 OpenSim 4.6 / Python 3.11.15，CPU、单线程数值库。测试包括错误身份/不完整或空预筛、未来初值隔离、长缺口保护、修复上限、未知偏移语义、数值边界与披露；没有选择器或 multi-start 进入核心。

`702aa91` 的 **3,084 项**、`5af3fb8` 的 **3,350 项去重资产**（后者包含前者，联合仍为 3,350 项）在测试前后全量哈希一致。相对 `5af3fb8` 的仓库差异仅新增文件；`plans/`、主树 master/XAlign、模型、掩码、证书、处置与阈值均未修改。失败试验没有删除：首轮因未支持原 `development_validation` 标签而失败，补齐标签后通过；各轮实现快照、日志与结果均保留。后续入口防漏检查没有修改冻结数值实现。

**没有推翻或新增的科学结论。** 此轮没有推翻已冻结 PASS/FAIL 或来源处置，也没有证明 Han、OpenCap、八基线已对齐；没有增加骨内解剖精度、惯性、力或 K/X/KX 资格。空双侧观测必须显示未检查；子坐标系偏移可编译回读，但本固定树求解器仍明确拒绝该未验证语义。全局 `A_qualified=false / k2_0_allowed=false` 不变。

完整路径与 SHA-256 见 [交接索引](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_k5_core_consolidation/handoff.json)；核心结果为 [最终回归摘要](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_k5_core_consolidation/equivalence_v4/summary.json)、[原始预筛账本](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_k5_core_consolidation/equivalence_v4/raw_prescreen_all_13.json)、[原冻结资产全集](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261127_k5_core_consolidation/frozen_inputs.json)。阶段提交为 `2d2d0eb`、`9acd4d0`、`1f6bc05`、`4c64e1b`；本报告与结果索引另行提交。本轮到此收口，等待审阅后再启动 Step 2。
