# A→K 构型交接契约与八基线 scoped 绑定

本轮验证的是：冻结 A 证据能否按演员／动作精确交接，八种表示能否通过同一公共公式与独立通道范围登记，以及任何缺失／篡改能否关闭准入。**契约、两层守卫与八基线绑定已实现；25 位演员获得来源准入，目标就绪数仍为 0。全仓 pytest 尚不能宣称全绿，环境与历史输入限制单列如下。** 没有执行目标投影标定、Andy IK、K2.0 大规模拟合或动力学实验。

**工作区与环境。** 从 `5dc2d3ffd4244d4d968911ac424bea76e621799a` 建立独立树 `/home/heinrich/MorionGen-k2-handoff`、分支 `codex/k2-0-handoff`。使用登记的 `/home/heinrich/.local/share/opensim-api/bin/python`：Python 3.11.15、OpenSim 4.6、NumPy 2.4.6、SciPy 1.17.1，CPU，OMP/OpenBLAS/MKL/NumExpr 均为单线程。未安装依赖、未启用其他环境或依赖覆盖层。参考树、主树和 `plans/` 未作写入；旧证书路径及哈希保持原文，新产物均写入本轮目录。回归 harness 逐字复制旧 JSON 输入与测试，改变输入／输出所在位置，不改变断言；Unix socket 测试使用短路径临时符号链接，实际文件仍落在本轮目录。

**交接语义。** [契约](/home/heinrich/MorionGen-k2-handoff/config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v1.json)固定独立 `M_A_native`、Rajagopal 2023／`rajagopal_base` 目标家族、原锁定与膝耦合、独立头颈附着和一演员一版本一构型。每个目标的固定几何、关节中心、ROM、锁定、耦合、映射、附着与来源身份分别受哈希和结构检查约束。加载器不调用逐动作构模入口；只读句柄检查使用前后哈希，拒绝既存输出及模型路径的符号链接、硬链接别名。七项缓存哈希同时绑定演员和版本，任一变化都会失效。

公共范围是 14 个核心体段加 Head，以及批准的肩／髋 swing-twist、带符号膝和复合踝；肘、头胸、腕保持 report-only。每体段六自由度与逐特征分量分别标识可观测性；缺失或奇异值保持无效，不填零、不进入零误差统计。公共 ROM 评分资产与目标模型坐标域分别绑定。右手 Y-up／重力 −Y 固定，世界换基仅左乘根／世界框架。

**来源与目标两层门禁。** 来源白名单为 BVH 16 位／1,372 条和 Andy 9 位／134 条，共 25 位／1,506 条，参数化测试逐项调用准入接口。Andy 原始 13 人／195 条分母不变：10 人保留，9 PASS、5124 FAIL，909／2193／8524 来源除名；5319 仅允许登记的 14 条，S2T2 拒绝。未知演员、动作、来源与未发证来源均拒绝。旧证书的外层身份，以及旁挂的公式探针、ROM、观测性和归因证据都核验哈希。目标登记表为空，所有合法来源在加载目标时均返回 `target_not_ready`。[拒绝账本](/home/heinrich/MorionGen-k2-handoff/develop_logs/test_runs/20261127_a_to_k_contract_and_baselines/guard_failure_ledger.json)记录 40 项来源拒绝／目标未就绪决策。合成模型只用于守卫故障注入，不代表完成任何演员投影。

**八基线结论。** 以下均为表示／通道范围内 PASS，不是完整演员 A 证书，也不是所有实录姿态均满足 ROM。SDK 数组按原路径和哈希复用，本轮没有重新运行 SDK 或生成动作。六个旋转基线复核旧 Y-up 模型、真实输出、已知状态与微扰；float32／float64 仍使用原登记误差预算。公共公式和换基不变性的统一门槛始终为 `1e-8°`。

| 基线 | SDK 精度层 | 公式探针数 | 公式最大误差（°） | scoped 范围 |
|---|---|---:|---:|---|
| ARDY | float64 | 60 | 1.42e-13 | 参数 FK、公共特征与可用 ROM 绑定 |
| CHOIS | float32 | 60 | 8.53e-14 | 同上；模板附加节点无独立解剖观测资格 |
| CLoSD | float32 | 60 | 5.68e-14 | 参数 FK、公共特征与可用 ROM 绑定 |
| DART | float64 | 60 | 8.53e-14 | 独立点／参数 FK 双通道；差异不抹除 |
| Kimodo | float64 | 60 | 8.53e-14 | 参数 FK、公共特征与可用 ROM 绑定 |
| PRIMAL | float64 | 60 | 8.53e-14 | 同上；模板附加节点无独立解剖观测资格 |
| MotionLCM | float32 SDK／float64 算子 | 50 | 8.53e-14 | 16 条保留特征记录，RIC 与 6D 编码算子分开 |
| OmniControl | float32 SDK／float64 算子 | 50 | 8.53e-14 | 1 条登记实录，RIC 与 6D 编码算子分开 |

合计 460 个公式探针，换基不变性最大误差 `2.56e-13°`。六基线 SDK 对照的 float64 位置最大误差不超过 `1.81e-15 m`，float32 不超过 `5.17e-7 m`；这些数值属于不同登记预算，不能混成一个精度等级。DART 独立点与参数 FK 的最大差仍为 **39.528699 mm**。MotionLCM 没有自身的旋转 FK 消费入口，沿用登记的共享 HumanML／OmniControl 参考实现；旧点输出样例仍为点通道。HumanML 旋转是编码约定，颈、腕和解剖轴向旋转不可观测；两者不获 full-SE3 或实际解剖 ROM 资格。完整数值、可观测掩码、证书与披露见[最终绑定索引](/home/heinrich/MorionGen-k2-handoff/develop_logs/test_runs/20261127_a_to_k_contract_and_baselines/validation_v4/baselines/index.json)。

发证接口要求全部必验项各有非空、内容绑定的证据。任一项失败不发证，仍保留完整检查集合；[五项失败控制](/home/heinrich/MorionGen-k2-handoff/develop_logs/test_runs/20261127_a_to_k_contract_and_baselines/negative_representation_controls/index.json)是故意置假的测试账本，不是八基线实测失败。直接及传递依赖检查覆盖新核心和来源适配器；历史模块未重新分类，旧看板兼容依赖没有进入新核心。

**看板与保全。** 唯一 closure 看板保留旧披露、导航和 30 秒刷新，增加契约身份、25 位来源准入、0 个目标就绪、8 项 scoped 绑定及拒绝原因。实际 HTTP 的首页／状态接口和 175 个证据链接均为 200，响应内容哈希吻合；仅对本轮契约副本做缺失／篡改注入时，状态接口均为 503，恢复后重新准入。页面执行脚本 15 项通过，包含原有 13 项及新增的两层状态／失效撤销测试。未声称完成浏览器截图验收。[HTTP 结果](/home/heinrich/MorionGen-k2-handoff/develop_logs/test_runs/20261127_a_to_k_contract_and_baselines/http_v2/result.json)。

原 3,350 项资产在实施前、数值验证后、核心回归前后和最终审计重新核验。新树与旧冻结清单相比，仅 4 个已授权看板文件产生新版本：配置、渲染器、HTML、刷新测试；原件保留不变。最终审计同时记录新树变更范围、主树状态及必读规则／计划哈希。参考树发现的未跟踪 `osim_han_opencap_prescreen.py` 未由本轮修改或纳入提交。

**测试结论与未通过范围。** 最终代码下新增 119 项测试全部通过，包括全部合法演员／动作、身份错配、缺失／篡改证据、七项缓存失效、模型域／耦合／附着篡改、路径别名、精度层级、可观测掩码及传递依赖检查。登记的 22 项核心、24 项旧 Python 门禁全部通过；另有 BVH／旧证书扩展回归通过。最终实服页面仍为 15/15。

全仓使用 `--continue-on-collection-errors` 实际执行，原始结果是 **940 passed、8 failed、7 skipped、16 collection errors**，不能标记为全仓验收通过。其中 16 项收集错误与 6 项执行失败来自登记环境缺少 `torch`、`psutil`、`cv2`、`requests`、`olefile`；1 项 K4 测试依赖的历史 `runtime_inputs/000/kimodo/candidate/motion.npz` 不存在；另 1 项来自回归 harness 的短路径别名与规范路径比较冲突。后者已限定短别名仅供 socket 测试使用，路径／socket 两组 **4 项专项复核通过**，未修改产品逻辑或旧断言。其余环境／历史输入问题保留为未解决项，没有通过缩小分母、跳过失败或更换环境制造全绿。[全仓原始日志](/home/heinrich/MorionGen-k2-handoff/develop_logs/test_runs/20261127_a_to_k_contract_and_baselines/full_regression_v4/pytest.log)、[路径修正复核](/home/heinrich/MorionGen-k2-handoff/develop_logs/test_runs/20261127_a_to_k_contract_and_baselines/path_regression_v1/result.json)。

失败迭代均保留：首次验证在登记完成前读取输入而失败；初次合成耦合故障注入 XPath 写错；传递依赖测试初版漏列已存在的 ROM 纯函数；旧回归首轮缺少输入副本／临时目录；后续路径隔离暴露 socket 长度和真实根目录问题。修正输入适配与测试夹具后相应专项通过，数值公式门槛、旧资格与旧证据均未改变。`validation_v2/v3` 为中间记录，最终交接仅以 `validation_v4` 为准。

最终保全与版本差异见[审计结果](/home/heinrich/MorionGen-k2-handoff/develop_logs/test_runs/20261127_a_to_k_contract_and_baselines/final_audit.json)，文件路径和 SHA-256 见[交接索引](/home/heinrich/MorionGen-k2-handoff/develop_logs/test_runs/20261127_a_to_k_contract_and_baselines/handoff.json)。

**未证明事项与下一步。** 全局 `A_qualified=false`、`k2_0_allowed=false` 保留，惯性、力学、骨内解剖真值及动力学派生四项资格均为 false。跨构型投影本底和同目标模型上的表示／求解误差仅冻结计算协议，实际数值均为 `not_run`。没有将 K 输出作为 A 真值，没有相减分位数，没有宣称有限求解达到严格数学下界。审阅后若继续，先处理全仓环境／历史输入缺口，再另行登记目标标定、附着、映射及独立验证；本轮不启动这些实验。

复核入口为 `bash scripts/run_k2_handoff.sh`。数值绑定使用 `python/scripts/osim_handoff_baselines.py validate --run-name <新目录名>`；回归使用 `python/scripts/osim_handoff_regression.py --run-name <新目录名> --suite full`；实服检查使用 `python/scripts/osim_handoff_http_check.py --run-name <新目录名>`。命令须在独立工作树执行，各运行目录拒绝覆盖旧结果。
