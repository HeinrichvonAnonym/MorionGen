# Step 1.5 活跃架构索引

机器清单：`config/evalkit_osim_alignment_v1/active_architecture_v1.json`。原目录是 119 个 Python 文件和 1 个 HTML 页面；逐项分类，不以删除或移动历史文件整理目录。

| 新代码公共入口 | 职责 |
|---|---|
| `motiogen.evalkit.alignment.core.osim_compiler` | `FixedSkeleton`、`compile_model`、`check_native_fk`、`audit_model`：复用现有纯运动学编译与原生回读，明确父/子坐标系偏移与世界向上轴。 |
| `motiogen.evalkit.alignment.core.optical_prescreen` | `RawMotion`、`freeze_detectors`、`mask_motion`、`scan_dataset`、`continuity_positions/frames`：原始光学质量、全演员全动作布局账本、相对左右方向证据和独立连续输入。 |
| `motiogen.evalkit.alignment.core.fixed_tree_solver` | `solve`：已验证求解器、末次梯度复检、100 ms 因果初始化、120 步预算；要求完整预筛凭据。 |
| `motiogen.evalkit.alignment.core.certification` | `evaluate`、`rom_report`、`validate_binding`、`optical_scopes`、`optical_checks`、`issue`：公共公式、双口径门禁、披露及统一证书输出。 |

Step 2 新光学源的调用顺序：

1. 来源适配器声明自然演员/模态、米制原始点、原始时钟、标定/验证角色、标记语义与分组、双侧向量和完整名单。读取器不调用 IK。保留来源特有字段和辅助点。
2. 在登记标定动作上冻结检测参数；`mask_motion` 只由原始几何/时序生成原因掩码。`scan_dataset` 在任何 IK 前扫描完整名单；跨动作点距跨度、标定冲突、动作内稳定度、日期/序列切换及相对左右方向均记证据，不自动处分来源。
3. 由适配器依据本源语义建立固定骨架及局部标记绑定。通过 `compile_model` 写入新的模型与哈希回执，`check_native_fk` 明确检查的帧数；旧模型直接只读验证。不得把惯性模板或另一光学源的标记定义默认为同源。
4. `solve` 只接收预筛凭据绑定的原始可靠观测。连续修复输出不得用于标定或评分；解析初值必须是同帧源构造，后续历史借用由核心限制为过去 100 ms。模型和配置在整次运行中冻结。保留所有状态、失败帧和原始分母。
5. 适配器提供明确公共特征语义、跟踪轴/零位、可观测掩码和批准 ROM 身份。`validate_binding` 做已知状态/微扰；`optical_scopes` 从完整可靠点残差池重算保留全集和非标定全集，不平均动作分位数。`optical_checks` 按冻结契约处理数值、工程门禁及每条披露。`issue` 要求全部必验项及对应哈希证据，FAIL 无通过证书。
6. 发布新来源对象索引后，通过唯一的 `dashboard_closure_v1.json` + `python/scripts/osim_alignment_dashboard_closure.py` 接入。不能再建旧看板入口；本轮没有修改任何现有页面/配置，也没有启动 Step 2。

八基线先由各自真实资产适配器解码到其声明的观测与固定树；完整框架、局部/位置/二维观测资格分别声明。能确定性转换的路线复用编译、回读和公共特征发证；没有光学标记的路线不伪装为光学 IK 输入，也不能因 FK 通过自动授予全部通道资格。

边界：`active_core` 中原有低层模块为已冻结实现依赖，新流程优先只用上述四个入口。`source_adapter` 仅承载来源语义/读取；`frozen_historical` 禁止被新内核直接或间接 import。原有实时看板的历史展示依赖作为冻结兼容岛保留；这不是新核心绕过边界的许可。旧 `dashboard_v1.json` 标记 `frozen_legacy`，内容保持原值。

第一代孤立点簇与第二代 MASI 的精确冻结模块清单见机器清单 `frozen_generations`；其余历史跑批、诊断和过时配置同样逐项登记。旧发证跑批也不作为新核心依赖，因为其 I/O/统计导入会加载旧代际模块。仅隔离数十行纯统计/门禁/源布局计算，数值底层仍调用原实现，并用冻结结果验证等价。

复用边界：当前长异常检测器仍要求两条登记标定动作；其他数量须显式评审，不能暗改权重。已验证 IK 对应父坐标系固定偏移；子坐标系偏移支持编译与回读，但尚未授予该求解器资格。质量检测参数不是工程验收阈值；修复上限沿用 100 ms 与原浮点时钟序列化容差。全局 A、K、X/KX 与载荷资格均不由这些包装自动获得。
