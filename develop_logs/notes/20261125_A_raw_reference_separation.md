# A 原始参考读取与旧 K 容器分离

共同演员验证中的 Silk 异常揭示了一个职责混用：原先 `degradation.reference.read_bvh` 计算原生 FK 后，立即构造 K 的 `Motion`，其坐标精度策略可能把原始有限位置改成缺失。A 不应隐式继承这类 K 输入政策。

现将原生 BVH 解码/FK 提取为 `read_bvh_native`，返回原始位置、旋转、时钟及声明结构。A 直接使用它；旧 `read_bvh` 仍包装为 `Motion`，保留旧 K／降级入口行为。拒绝源坐标异常由 A 事先冻结的数据准入契约负责，不靠改变参考值达成。

冻结 v4 后重新构建、验证同一批 16 个演员和 1,372 条验证记录。16 份 OSIM 与 v3 逐字节相同；已知状态、逐记录误差、各部位误差、世界轴以及数值界全部逐字段相同，16/16 仍通过。没有通过重构重算或改写旧分数。

82 项相关测试通过，新增测试证明：巨大有限原始坐标在 A 参考中原样保留，旧 K 的缺失策略仍生效，而 A 准入独立拒绝源域异常。最初测试把字符串传给只接受字节的 A 读取接口，失败日志 `alignment_tests_v4.log` 保留；修正测试输入后记录为 `alignment_tests_v4b.log`，没有掩盖实现失败。`registration_v4.json` 在数值实验前被 `registration_v4b.json` 替代，以保持旧接口两套名字列表的独立性。

最终数值证据：`develop_logs/test_runs/20261125_osim_admitted_actors/registration_v4b.json`、`models_v4/index.json`、`validation_v4/index.json`、`comparison_v3_v4.json`。当前 A 的完整生理／ROM 和全来源资格仍未通过；k2_0 没有启动。
