# OpenCap subject11 单条源隔离与 scoped A 收官

本轮按审阅批准，仅隔离 `subject11/squatsAsym1`，复用原 14 段模型与其余 16 条冻结轨迹，**0 次标定、0 次 IK 重跑**。统一验收契约下 **subject11 双口径 PASS，已签发 scoped A 证书**；OpenCap 七位保留演员现为 **6 PASS / 1 FAIL**，subject2 继续 FAIL 留库，未新增处置。

原始 **10 人 / 170 条 / 86,582 帧**与 v1 历史完整保留。新隔离绑定 b14d30e9 的原始几何证据：两组同时对调 `L_thigh1↔L_thigh3`、`L_thigh2↔L_thigh4`，膝点不变，1,414/1,414 帧支持，点距成本中位数 18.75→1.50 mm。该条是非标定，按 1/17＝5.88% 单条处理；原 `walking2 + squats1` 不变。原标签未改，处置依据是批准的源对应证据，不是残差删动作。全库保留名单变为 117 条 / 57,125 帧，原三位演员除名与 subject4 单条隔离原样继承。

| 口径 | 条数 / 帧 | 原可靠评分观测 | P50 / RMS / P95（mm） | 收敛率 |
| --- | --- | --- | --- | --- |
| 保留全集 | 16 / 7688 | 361122 | 4.79 / 8.75 / 16.98 | 99.987% |
| 保留非标定 | 14 / 6203 | 291421 | 4.90 / 8.90 / 17.37 | 99.984% |

与原全集 RMS/P95 15.49/21.10 mm 相比，隔离后为 8.75/16.98 mm；非标定从 16.56/22.30 降至 8.90/17.37。所有失败帧仍保留在分母，剩余 1 帧未收敛；没有调整 P50≤6、RMS≤10、P95≤20 mm 或收敛率≥99.5% 的门槛。

**披露仍然必要。** 全集/非标定 P99 为 31.57/32.31 mm；骨盆 P95 **38.72/39.62 mm** 触发两项区域披露，已附逐动作、逐标记及原始同段点距证据并绑定证书。PASS 仅覆盖声明的固定表面跟踪与公共 ROM 公式，不代表所有区域低残差、独立骨轴真值或全动作 ROM 合法性。无头簇、无独立手段、单点肩带及 HJC 不作表面观测等限制全部沿用。

**验证与边界。** 逐条核验模型/轨迹/源掩码 SHA、原时钟、有限残差域与原可靠观测域一致，修复点入标定/评分为 0。复用的全 7,688 帧原生 OSIM FK 证据最大差 **9.60e-15 m**；重新执行公共已知状态/微扰探针，误差 **1.14e-13°**。证书独立结构检查通过，三项处置回归通过（唯一允许记录变化、禁止隔离标定、拒绝重复分母）。首次启动因前置保全扫描尚未结束被守卫拒绝，尚未产生处置或评分；日志保留，扫描完成后正常收官。

这验证了批准隔离后的既有模型和轨迹达到工程契约，未证明双交换的唯一物理成因、其余源记录绝无标签异常、或 Han 任何改法会成功。subject2 与其余五位 PASS 的模型、轨迹、评估和证书均未改；原 v1 处置、Han 09e80de 结果、3,350 项旧冻结资产、8,884 个基线仓库文件/链接及主树原有 406,966 个文件/链接均不变，master/plans、core、看板与 a_to_k 保全。严格主树清单检查发现运行期间新增了 `develop_logs/notes/20261128_akx_roadmap_gantt.html`；该文件不在本任务写入路径，未覆盖或回滚，差异单独留档，不能宣称整个主树清单完全不变。全局 `A_qualified=false / k2_0_allowed=false`。

[版本化处置 v2](/home/heinrich/MorionGen-k5-actor-prior/config/evalkit_osim_alignment_v1/opencap_optical_disposition_v2.json)继承原 v1 的内容哈希，只保存轻量完整名单与批准差异；[证书](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/notes/20261128_opencap_subject11_certificate_v2.json)、[小摘要](/home/heinrich/MorionGen-k5-actor-prior/develop_logs/notes/20261128_opencap_subject11_closure_summary.json)、[外置完整评估](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_opencap_s11_and_han_pilot_v2/opencap_subject11_closure/run_v1/evaluation.json)、[强制披露附件](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_opencap_s11_and_han_pilot_v2/opencap_subject11_closure/run_v1/attribution.json)、[独立审计](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_opencap_s11_and_han_pilot_v2/opencap_subject11_closure/run_v1/closure_audit.json)、[资产保全](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_opencap_s11_and_han_pilot_v2/protection_after_opencap.json)、[产物清单](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_opencap_s11_and_han_pilot_v2/opencap_subject11_closure/run_v1/delivery_manifest.json)可直接追溯。Git 不包含模型或轨迹副本。本阶段独立提交；Han A/B 的数值改动另行登记、单独提交。
