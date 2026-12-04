# A 模型构建阶段 1：肩带、头颈进入 OSIM

目标是把旧模型省略的活动链实际放进 OSIM，同时验证多记录能否共用固定几何。本阶段没有运行 K，也没有修改 ROM 资格。

已实现通用固定骨架 OSIM 构建器，保留源关节的完整层级和轴序；颈、头、脊柱和左右肩带由 OSIM 自身 FK 计算。多记录标定按 recording 等权，冻结所有局部偏置；任何记录不满足共同几何时拒绝构建该演员，不通过重命名自然演员、取平均后忽略残差或删除部位放行。

在原始 BVH 的 16 个自然演员身份上执行了实际构建：10 个共同几何模型通过其后两条不同记录的原生 FK 对照，共 20 条验证记录、44,366 帧。全部源节点都参与检查。这是源表征几何的成功实现，不是人体解剖、批准 ROM 或整个 A 的通过证书。部分记录是同一动作的不同重复，且材料已有 S0 曝光，因此仍需补足跨动作和独立验收；本轮没有把它们冒称盲验。

另外 5 个自然演员出现跨记录固定几何冲突，1 个存在拓扑表达差异。失败全部保留，接着分别处理源坐标/拓扑规范化与演员—rig 身份冲突，不能把六个失败从登记集合中去掉。

5 项新的独立单元测试验证了六种原生 Euler 轴序、OSIM 内肩带/头颈 FK、禁止平均掩盖体型冲突、重复记录不能算两份标定、禁止逐记录变拓扑及冻结几何不可变。开始时 CustomJoint 构造触发 Python 绑定崩溃；定位到临时 Function 的设置接口后，改用属性复制接口 `set_function`，5 项测试通过，原故障代码和日志保留。

构建器明确将 native coordinate chart 与生理 ROM 分开。为载入运动学系统提供的惯性占位值没有负荷资格，模型收据中 `actor_A_qualified=false`、`K_allowed=false`。不会凭“能生成 .osim”或本轮数值一致性给临床/负荷结论盖章。

实验代码、原始压缩包和输入清单在运行前登记并保存副本，运行后复核身份。结果：[bvh_v1/index.json](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261125_osim_alignment_actor/bvh_v1/index.json)；登记：[registration_v1.json](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261125_osim_alignment_actor/registration_v1.json)。下一步继续修复拓扑/源表征规范化，建立实际八基线资产的独立 FK 对照，同时推进自然演员共同模型和 ROM 映射的剩余证据。
