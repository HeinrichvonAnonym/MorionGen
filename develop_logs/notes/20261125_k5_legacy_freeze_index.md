# K5 旧版冻结与复现索引

2026-11-25；工作树 `/home/heinrich/MorionGen-k5-actor-prior`。

本阶段验证重构前的工作状态可追溯、原资产可读、登记样例可复现。冻结完成；这不是旧方法通过新 A/K 契约的证明。

- 快照包含 63,851 个文件、15,897,305,962 字节，登记引用无缺失；包含原有已跟踪修改、未跟踪实现、配置、模型、ROM、登记、结果和失败记录，另存环境身份与 Git 差异。复制时核对源和副本 SHA-256，并将副本文件设为只读。
- 已直接加载快照中的 27 个演员 OSIM，初始化成功；快照中的登记输入和历史结果可读取。
- 用冻结代码重新运行旧登记路线 `019_motionlcm`。496 帧保存数组与历史结果逐值一致，最大差为 0；选择仍为 `pelvis_continuity`，旧演员硬门通过。
- 旧开发门原值保持：29 路中严格通过 21，旧头胸特例 2，剩余失败 6。六条为 `000_ardy`、`000_kimodo`、`000_motionlcm`、`000_primal`、`028_chois`、`046_kimodo`。特例不改记为新口径的通过。
- 既有 K4 冻结库保留，未重写。

机器索引是 [legacy_freeze_index.json](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261125_osim_alignment/legacy_freeze_index.json)。它绑定完整清单、环境、补丁、旧开发门、复现结果和快照读取验证。

完整快照清单：[manifest.json](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/test_runs/20261125_osim_alignment/legacy_k5/manifest.json)。实际存放于数据盘；本路径为工作树内的链接。旧 K4 索引：[K4 manifest](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/evalkit_k4_frozen_20261121/manifest.json)。

复现的边界需要保留：本次完整运行使用冻结代码以及原绝对路径上与快照身份一致的资产；另行验证了快照资产自身可读。尚未验证迁移到另一台机器、改写全部绝对路径后的离线运行。冻结不包含整个 Python 环境的可执行安装包，环境身份已经记录。

首次冻结尝试在复制前因登记格式中 `routes` 的字典/列表差异退出，失败日志保留；修正冻结脚本后重新创建了完整快照，没有把失败尝试当作成功。

新版工作进入独立 `alignment` 包、独立配置和 `develop_logs/test_runs/20261125_osim_alignment`；现有 K5 调用和结果仍保留旧行为。A 阶段结论见 [A 失败与缺口报告](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/notes/20261125_osim_alignment_A_failure_report.md)。
