# Andy 原始采集证据：QTM 获取及读取登记

目标是核查 CSV 导出未保留的同步、标定和点位依据，不用当前跨来源拟合残差反推误差界。共同模型及原生回归已在前一阶段提交；本阶段继续解决 Andy，未转向其他金标，未启动 K。

官方 `qualisys_qtm.zip` 已登记全量下载：13 位原始演员、195 条记录、6,085,755,677 字节，发布者 MD5 `1f956e05f0b3b5cd8c49899b121cfc60`。代码、配置、下载环境和资料身份保存于 `develop_logs/test_runs/20261126_osim_andy_qtm/registration_v1.json`。下载继续运行；整包校验之前不进入源证据验收。

格式检查仅使用已完成且逐块校验的原始字节，以及 ZIP 的完整成员 CRC。首条 QTM 是标准 CFB 容器，能读到 `Measurement/Calibration`、相机、采集、帧和文件信息流；字面文本引用 `20180619_131918.qca`。压缩包完整目录只含 195 个 QTM，没有独立 QCA。容器检查不等于解释其私有字段，更不等于标定精度通过。

新增读取器只保留流身份、完整哈希、原始可打印字节及偏移。私有数字字段不按“看起来合理”猜测类型；`SMPTE enabled` 等名称不被当成设置已开启。相邻 ASCII/UTF16 可以产生重叠的可打印串，测试发现这一歧义后明确保留“未验证字段边界”，没有伪造解析成功。失败测试保留，修正后的两项测试通过。原始 CFB 解析复用官方 `olefile 0.47` 源码并保留许可、发行包 SHA256；未修改共享 Python 环境。

全量元数据任务已冻结为 `metadata_registration_v2.json`，涵盖原始 195 条记录；只有发布者整包校验完成后才能运行。早期 v1 登记及失败测试保留，不覆盖。读取器不会授予 A、物理同步或测量误差资格。

Qualisys [导出说明](https://docs.qualisys.com/qtm/content/processing_measurement/export_to_mat_format.htm) 提醒软件采集开始时间可能不对应首帧，不能直接作为跨设备同步依据。[标定说明](https://docs.qualisys.com/qtm/content/running_the_system/reprocess_calibration.htm) 区分采集所用标定与当前标定。[时间戳说明](https://docs.qualisys.com/qtm/content/project_options/timestamp.htm) 描述独立硬件时码，但不能据此推断本批数据实际启用了它。通用的标定质量警告阈值不作为本数据误差界。

下一步是完成官方整包校验，执行已登记的全量元数据读取，并核对可用字段能否证明同步及独立测量误差。若字段语义仍无依据，保留未获资格；不得用这次下载或容器读取完成替代 Andy 对齐完成。
