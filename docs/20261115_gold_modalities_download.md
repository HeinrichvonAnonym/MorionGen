# 金标补充模态下载与完整性校验

完成时间：2026-11-16T01:32:32+08:00（北京时间）

本次获取 AndyData 两路真人相机的完整公开发布包（camera1 原包缺一个试次，双路覆盖 194/195），重新下载原先不完整的惯性 C3D 包，并获取 Falling Heads 与站立／步行扰动的完整公开文件。下载总量为 19.443 GB，共 1101 个源站文件；全部通过官方 MD5 或源站单段 MD5 ETag 核对，同时登记 SHA-256。

## 本地位置与完成范围

数据根目录：`/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets`

| 来源 | 根目录下的位置 | 已完成 |
| --- | --- | --- |
| AndyData | `andydata_lab_oneperson_v1/files`；可直接使用的解包文件在 `extracted` | 两路相机包与 xsens_c3d.zip；camera1 为 194 个、camera2 为 195 个，双路配对 194/195；389 个视频全文件解码；195 个惯性 C3D 文件头及试次覆盖检查通过；三个 ZIP 全成员 CRC 通过 |
| Falling Heads | `falling_heads_v1/emg` 与 `falling_heads_v1/trajectories` | DaRUS 1038 的 105 个文件、1132 的 24 个文件；102 个肌电试次数值可读、时间单调、有限值检查通过；20 张轨迹表各 150×51，覆盖两种体位各 51 个试次，列标识与有限值通过 |
| 站立／步行扰动 | `neck_perturbation_ds003739_v1` | 969 个公开文件；30 人、120 组 SET/FDT 及通道表配套；记录尺寸与数据引用一致 |

OpenNeuro 的原始目录结构被保留。其发布文件将 EEG、EMG、EOG、头／骶部位置与牵拉力放在同一记录中；未为减少体积而删除其他通道。Falling Heads 的“完整”指所列两个公开数值数据发布的完整文件，不包括需要另行申请的原始高速视频。轨迹源说明的触发位置为第 17 帧，摄影机坐标的 y 轴沿重力方向，原点与论文坐标不同；后续逆动力学接入必须显式处理坐标变换。

不完整的旧 `xsens_c3d.zip` 在新包校验通过后保留为 `xsens_c3d.zip.incomplete-before-20261115`，现用同名 ZIP 为校验通过的新包。分段传输的临时片段在合并校验通过后清理。

## 官方源包缺口

`Participant_3327_Setup_A_Seq_4_Trial_2` 缺少 camera1 真人视频，camera2 和惯性 C3D 均存在。因此，两路官方发布包已完整下载，但双路真人视频覆盖是 194/195；至少一路视频覆盖 195/195。此缺口是与官方 MD5 一致的源包本身缺文件，不是本次传输遗漏。

已核对 Zenodo 两个公开版本及[项目官方入口](https://andydataset.loria.fr/index.html)。旧版 `videos.zip` 中该试次与当前 Xsens 化身视频的大小和 CRC 相同，不能用于补齐真人 camera1。当前公开发布中未找到可替代的真人视频；若必须达到 195/195 双路覆盖，需另行取得作者提供的缺失 camera1 文件。对应证据保存在运行目录的 `andy_source_coverage_check.json`、`zenodo_versions.response` 和 `missing_camera1_alternative_check.json`。报告的主热图按“至少一路视频”记 195/195，并在行说明和记录字段中单列双路覆盖与缺失项。

## 空间与校验

预检为下载量预留三倍空间用于下载、解包及初步分析，另保留 80 GiB 安全余量。下载前可用空间为 891.6 GiB；下载和校验后为 862.4 GiB。传输期间持续检查 80 GiB 下限。

源站大小和 MD5 校验、解包 CRC、视频完整解码与数值文件结构检查已经完成。视频按文件名配对不等于精确时钟同步；肌电质量、缺失处理、事件对齐、头胸姿态可观测性和肌骨模型准确性仍属于后续开发。新增模态不自动改变既有校准／验证受试者划分。

日志与运行证据目录：`develop_logs/test_runs/20261115_gold_modalities_download/`。其中 `manifest.json` 记录来源与预期大小，`download_results.json` 记录逐文件校验和，`archive_verification.json` 记录 ZIP 与视频校验，`neck_verification.json` 记录颈部数据结构，`verification_summary.json` 为汇总。每个数据目录另保存 `modalities_download_20261115.json` 来源清单。

## 公开来源

- [AndyData 官方发布](https://zenodo.org/records/3254403)
- [Falling Heads 肌电](https://doi.org/10.18419/darus-1038)
- [Falling Heads 轨迹](https://doi.org/10.18419/darus-1132)
- [站立／步行扰动 OpenNeuro 发布](https://openneuro.org/datasets/ds003739)
