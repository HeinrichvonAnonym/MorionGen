# BVH 保留演员公共特征与证书收口

本阶段针对既有 16 位演员补齐公共解剖特征／已批准 ROM 绑定，并验证映射公式，不重新评价数据源的骨内解剖真实性，也不据动作越界撤销正确的转换公式。

- **完成**：16/16 预登记对象门禁通过；每人 60 个已知状态／微扰，共 960 个。最大特征误差 `1.4211e-13°`，原生 OSIM 位置／旋转矩阵差分别 `6.6613e-16 m`、`1.5543e-15`，低于预登记数值界。
- **复用的证据**：`models_v3` 与 `validation_v4` 所引用模型逐人哈希相同，映射除模型路径外语义相同。原始证据覆盖 1,372 条记录、1,274,755 帧固定几何检查、87,421 个源帧 FK 抽检、3,424 个原有已知状态；不将抽检写成全帧原生 FK。
- **已绑定**：肩、髋、带符号膝、单足段复合踝。肘、头胸、腕的轴／零位／公式已验证，但批准资产没有统一准入范围，故只报告。独立距下与第一 MTP 未获观测资格；BVH 原生趾节点仍完整保留。
- **未证明**：所有实录动作均处于 ROM 内、内部解剖轴真值、惯性参数、力学及 K/X/KX 有效性。本轮没有重跑全部实录动作的 ROM 筛选；已知状态中刻意包含越界输入，公式仍须正确。

所有证书显式保持 `inertia_verified=false / force_eligible=false / anatomical_bone_truth=false / k2_0_allowed=false`。证书的 `complete_A_object` 仅指预登记的该 BVH 对象范围，不代表全局 A 完成。

实现提交：`5024ab1`（公共特征）、`6bc396e`（预登记与门禁）。针对性公共特征测试 5 项、证书与作用域门禁测试 11 项通过。

产物索引：`develop_logs/test_runs/20261127_andy_bvh_closure/bvh_certificates_v1/index.json`，SHA256 `536bdeeb1843a7c4996f55df7f436098086c83b1e2518a16d255e93ce8fbc25a`。逐演员 `object.json / public_features.json / feature_probes.json / certificate.json / gate.json` 均在该目录，旧模型与结果未覆写。
