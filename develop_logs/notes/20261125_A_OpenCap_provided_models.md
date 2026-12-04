# A：OpenCap 数据集提供的共同演员模型与原始动作

本阶段验证数据集原有定义与运动是否自洽，排除逐动作重新建模。使用 Mocap 分支的原始 scaled OSIM、每条动作的 IK 设置及原始 MOT；不使用 Video 预测或 agent 生成模型，也没有运行 K。

10 个演员、160 条动作、70,661 帧全部完成。每个演员的 16 个动作设置都引用同一个演员模型；源模型、关节框架、函数、范围、耦合、锁定、世界重力及动作身份已冻结。22 个身体部件都进入对照，未删除髌骨等失败部位。原始坐标在 OpenSim 与独立参考端产生的最大位置差为 1.30e-15 m，最大旋转差为 7.37e-16 rad。独立参考由 Nimble 的主体 FK 和两块髌骨的源函数解析计算组成。

发现并解决了三个实现问题：

- `inDegrees=yes` 仅作用于 OpenSim 的 Rotational 坐标。平移和 Coupled 坐标保留原生数值；髌骨 beta 原本已经是弧度。两条原始线性耦合在全部帧上满足源文件打印精度，最大误差 5.09e-9，未把重算耦合值冒充逐字保留原字段。[OpenSim 单位转换实现](https://github.com/opensim-org/opensim-core/blob/4.5.2/OpenSim/Simulation/SimbodyEngine/SimbodyEngine.cpp#L827-L867)
- Nimble `loadMot` 经过 ball space 再转换欧拉角，10 条动作出现等价换支，坐标数值可以相差 pi；实际变换仍一致。限位、锁定与 ROM 后续只能使用保留的原始坐标，不能使用换支后的数值。非 Euler 坐标和时间的读取差均为零。[Nimble 读取实现](https://github.com/keenon/nimblephysics/blob/master/dart/biomechanics/OpenSimParser.cpp)
- Nimble 按名称跳过左右髌骨。参考端采用可逆的标识符别名，逐字逆变换验证原模型内容未改变；原演员资产保持原样。继续全帧检查后，原生样条外推在 3 条动作失败，最大 0.2295 mm。独立实现按原始节点求解三次样条二阶导系统，并在区间外使用源定义的端点线性外推，统一计算全部髌骨状态；未按误差择优切换。原生 SDK 失败另列，未抹除。[源样条定义](https://github.com/opensim-org/opensim-core/blob/4.5.2/OpenSim/Common/SimmSpline.cpp)

验收口径没有使用 5 cm/5°，也没有放宽既有数值预算。8 项测试覆盖单位、原始耦合检查、别名可逆性、样条内插及外推；实际双引擎回放覆盖全部源帧。

证据位于 `develop_logs/test_runs/20261125_osim_opencap/`：`registration_v6.json`、`native_v6/index.json`、`validation_v6/index.json`、`tests_v6.log`。v1 单位拒绝、v2 欧拉角直接比较失败、v3 登记后发现缺失部件、v4 SDK 接口错误、v5 外推失败均保留，之后的结果没有覆盖它们。每轮运行使用冻结实现、配置、资产和环境，运行期间未修改其依赖。

这证明共同源模型和源坐标映射的数值实现，不证明这些 IK 状态就是独立测得的解剖真值。模型没有独立头颈运动链，不能授予完整头颈资格；光学测量误差界、演员批准 ROM 的绑定和正式数值预算审计仍需独立完成。全部结果保留 `A_passed=false`，k2_0 未启动。

下一步是执行已授权的光学数据剔除策略：把完整原始名册强制接入 Andy 标定/验证入口，覆盖所有保留记录，同时继续保留测量和解剖资格缺口。
