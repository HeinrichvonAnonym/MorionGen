# 非主线观测探针封存

Andy 尚未闭合时启动 OpenCap 工作属于推进顺序错误。用户纠正后停止进一步推进；核对时该轮已经结束，没有仍需终止的 OpenCap 进程。保留原始结果，不补跑、不推广结论。

封存本阶段四个新增文件：`declared_observations.py`、对应测试、Python 实验入口和 `opencap_observations_v1.json`。三个针对性测试此前通过；已登记实验的结果位于 `develop_logs/test_runs/20261125_osim_opencap_observations/validation_v1/`，冻结登记及实施副本同时保留。实验只涉及原始局部标记点的确定性变换，原发布者 IK 不可作为光学解剖精度的独立参考，未授予 A 资格。

此提交解决未跟踪文件悬留问题，不代表恢复该来源开发。当前主线仍为 Andy；审计完成后先修正演员对象、映射语义和验收契约的缺口。停止扩展的记录为同目录下 `andy_priority_v1.json`。
