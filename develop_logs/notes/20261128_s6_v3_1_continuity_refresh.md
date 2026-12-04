# S6 v3.1：冻结几何上的纯源连续性刷新

本轮承接 `4c9a187a`，只检验预登记的源断口重置、掩码安全初始化和段内差分，复用原 v3 的 16 套模型、头颈附着、局部架与原校准划分；没有重标定、改域、改 G1 权重或增加候选。929 条 / 1,720,965 帧已全部重新投影并完成 OpenSim 4.6 逐帧读回，看板已切换 v3.1。

**结论：BVH 大分支错误得到显著修复，但不能宣布 16 Dev 质量已全面收口。** SlikWeaving/S01 与 MasticCultivation/S02 校准集位置 RMS 从 121.86/129.41 mm 降至 10.33/10.85 mm；11 位 BVH 未收敛帧全部清零。与此同时，Andy/5521 左上臂 P95 从约 43 mm 退化到 289–293 mm；全部未收敛帧从 105 增至 313，均在 Andy。保留这个负结果，不据此调阈值、删除帧或修改模型。建议本提交作为可审计的 v3.1 结果等待双分支审阅，**暂不将其视为可无条件进入 8 基线拟合的质量通行证**。

残余力告警为 **783 → 54 条**，但新审计覆盖更多段端与未收敛邻域，不能解释为完全同采样点的纯求解收益；旧采样索引与有效连续段交集上的新告警为 41 条。仍有高达 894.51 kN 的段内数值尖峰，不能声称动力学异常已解决。

## 逐演员配对结果

下表位置为 15 段全部有效观测合并分布；逐体段 P50/RMS/P95、相对旋转、根点/双踝、域分账和足底代理见紧凑摘要及每位演员的 `audit/result.json`。校准/验证保持原划分；32 个集合的 1,344 组位置、旋转与几何有效计数逐项相等，无缩小分母。

|演员／集合|帧数|v3 位置 P50 / RMS / P95 (mm)|v3.1 位置 P50 / RMS / P95 (mm)|最差体段 P95：v3 → v3.1 (mm)|未收敛 v3 → v3.1|
|---|---:|---:|---:|---|---:|
|bvh/AirplaneRiveting/S01 / 校准|17120|4.94 / 8.20 / 16.06|4.94 / 8.20 / 16.06|LForearm 20.02 → LForearm 20.02|0 → 0|
|bvh/AirplaneRiveting/S01 / 验证|12309|6.81 / 11.05 / 20.68|6.81 / 11.05 / 20.68|Thorax 47.67 → Thorax 47.67|0 → 0|
|bvh/AirplaneRiveting/S02 / 校准|13370|6.69 / 11.86 / 25.11|6.69 / 11.86 / 25.11|LForearm 33.83 → LForearm 33.83|0 → 0|
|bvh/AirplaneRiveting/S02 / 验证|34344|13.19 / 17.12 / 30.31|13.19 / 17.12 / 30.31|RForearm 41.96 → RForearm 41.96|0 → 0|
|bvh/LAB/S2 / 校准|1277|0.99 / 6.46 / 14.04|0.98 / 5.33 / 13.93|LForearm 15.11 → LForearm 15.11|0 → 0|
|bvh/LAB/S2 / 验证|65362|9.48 / 20.31 / 34.42|9.26 / 16.75 / 33.17|Thorax 66.69 → Thorax 64.58|4 → 0|
|bvh/LAB/S4 / 校准|1219|0.80 / 7.27 / 16.98|0.78 / 6.74 / 16.93|RForearm 17.37 → RForearm 17.35|0 → 0|
|bvh/LAB/S4 / 验证|65106|10.32 / 16.20 / 29.60|10.21 / 15.06 / 29.07|Thorax 54.50 → Thorax 53.83|0 → 0|
|bvh/LAB/S5 / 校准|1214|1.19 / 7.81 / 12.01|1.17 / 4.27 / 11.92|RForearm 13.05 → RForearm 12.96|0 → 0|
|bvh/LAB/S5 / 验证|63591|12.89 / 50.47 / 102.44|9.70 / 20.30 / 43.77|RHand 284.01 → Thorax 82.16|4 → 0|
|bvh/LAB/S6 / 校准|1474|0.83 / 6.84 / 17.88|0.82 / 6.38 / 17.81|LForearm 19.10 → LForearm 18.97|0 → 0|
|bvh/LAB/S6 / 验证|71608|11.90 / 22.31 / 41.18|11.82 / 20.32 / 40.49|Thorax 84.66 → Thorax 84.10|2 → 0|
|bvh/LAB/S9 / 校准|1356|1.35 / 6.09 / 10.49|1.34 / 4.52 / 10.40|RForearm 10.67 → RForearm 10.66|0 → 0|
|bvh/LAB/S9 / 验证|70955|11.76 / 26.17 / 54.57|11.55 / 21.25 / 47.45|RForearm 100.89 → Head 72.60|0 → 0|
|bvh/LAB/S10 / 校准|1232|1.73 / 7.76 / 16.62|1.72 / 6.50 / 16.53|RForearm 17.07 → RForearm 17.06|0 → 0|
|bvh/LAB/S10 / 验证|59774|11.42 / 27.14 / 49.86|11.26 / 22.33 / 47.40|Head 83.55 → Head 81.99|1 → 0|
|bvh/MasticCultivation/S01 / 校准|2446|6.31 / 49.58 / 27.59|6.30 / 13.48 / 27.53|RForearm 46.95 → RForearm 46.86|2 → 0|
|bvh/MasticCultivation/S01 / 验证|37522|17.71 / 56.27 / 86.15|16.01 / 27.35 / 48.50|RUpperArm 367.30 → RFoot 128.14|33 → 0|
|bvh/MasticCultivation/S02 / 校准|631|58.99 / 129.41 / 284.13|9.63 / 10.85 / 16.86|LForearm 327.50 → RForearm 32.04|0 → 0|
|bvh/MasticCultivation/S02 / 验证|11113|16.28 / 47.33 / 112.28|14.70 / 36.57 / 85.43|RForearm 182.25 → RFoot 144.60|2 → 0|
|bvh/SlikWeaving/S01 / 校准|6148|18.51 / 121.86 / 312.45|4.33 / 10.33 / 22.78|LUpperArm 346.29 → RForearm 40.57|1 → 0|
|bvh/SlikWeaving/S01 / 验证|159393|9.12 / 72.16 / 179.09|6.77 / 13.20 / 27.75|LUpperArm 329.79 → RForearm 55.90|55 → 0|
|andy/2274 / 校准|28910|13.31 / 23.30 / 46.08|13.01 / 23.23 / 45.23|RFoot 94.87 → RFoot 94.76|0 → 0|
|andy/2274 / 验证|171630|13.42 / 24.81 / 49.88|12.94 / 24.59 / 49.48|RFoot 92.17 → RFoot 92.25|0 → 86|
|andy/3327 / 校准|37709|15.22 / 28.87 / 64.32|15.11 / 32.30 / 67.04|Thorax 117.43 → Thorax 117.43|0 → 0|
|andy/3327 / 验证|201241|14.55 / 26.17 / 55.80|14.56 / 37.47 / 61.47|Thorax 103.80 → Thorax 105.65|0 → 81|
|andy/5319 / 校准|30584|11.41 / 19.12 / 35.16|10.56 / 18.91 / 34.41|LUpperArm 73.92 → LUpperArm 74.00|0 → 0|
|andy/5319 / 验证|132409|11.98 / 20.71 / 36.28|11.14 / 19.76 / 37.11|RUpperArm 84.72 → LUpperArm 79.04|0 → 98|
|andy/5521 / 校准|27170|12.44 / 21.14 / 40.27|13.90 / 45.25 / 88.23|RUpperArm 85.00 → LUpperArm 293.00|0 → 0|
|andy/5521 / 验证|179832|12.46 / 21.12 / 39.76|13.76 / 49.02 / 101.59|Thorax 74.48 → LUpperArm 289.02|0 → 13|
|andy/8410 / 校准|31147|12.36 / 25.06 / 53.28|12.15 / 26.55 / 55.99|RUpperArm 87.47 → RUpperArm 88.28|0 → 17|
|andy/8410 / 验证|181769|12.20 / 26.50 / 56.02|12.07 / 27.28 / 58.24|RUpperArm 115.61 → RUpperArm 115.95|1 → 18|

重点异常的直接复检：

- SlikWeaving/S01 校准：LUpperArm P50 `317.78 → 4.06 mm`，RForearm P50 `246.02 → 24.36 mm`。
- MasticCultivation/S02 校准：L/R Forearm P50 `287.34/271.83 → 12.91/15.77 mm`。
- MasticCultivation/S01 验证：Pelvis、L/R Thigh、RUpperArm P95 `191.46/154.36/222.03/367.30 → 43.14/44.47/51.63/37.23 mm`。
- LAB/S5 验证：RHand P95 `284.01 → 48.12 mm`，P50 `13.08 → 9.67 mm`。

因此原先 246–318 mm 的主体异常并非必须重标定几何才能改善；但“最差体段全线正常”仍不成立：Mastic S01/S02 验证最差 RFoot P95 仍为 128.14/144.60 mm。Andy/5521 的左上臂退化也不能归为改善后自然剩余的模型族上限；本轮没有单独消融重置与安全种子，不做这样的因果断言。

## 残余力、未收敛与连续段分母

仅在源连续段内做两次差分；不跨断口或无观测区。原 v3 已冻结的未分段 ID 只作为读取的历史对照，正式 v3.1 没有计算新的未分段差分。原 v3 有 32,952 个 ID 采样点，其中 32,060 个在新源连续段内可定义；新固定审计策略共抽检 89,742 点，增加段首尾、段内最大加速度/跳变和未收敛邻域。主结果保留全部新增抽样，不能以 41 条交集告警替代 54 条完整告警。

全部 1,720,965 帧均保留：差分可定义 1,714,169 帧，未定义 **6,796 帧 = 91 无观测占位帧 + 6,705 个短于 3 帧的有观测段帧**。未定义 qd/qdd/ID 为 NaN；可定义但未抽检的 ID 也为 NaN，并以独立状态码区分，未填零。无观测帧 `status=-1`，持有上一可行 q，不作为运动真值。全部 929 条动作均有可审计采样点。

|演员|动作数|告警 v3 → v3.1|v3.1 旧索引交集告警|新抽检峰值 kN|差分未定义帧|未收敛 v3 → v3.1|
|---|---:|---:|---:|---:|---:|---:|
|bvh/AirplaneRiveting/S01|9|0 → 0|0|2.97|0|0 → 0|
|bvh/AirplaneRiveting/S02|6|0 → 0|0|2.12|0|0 → 0|
|bvh/LAB/S2|79|79 → 0|0|7.16|79|4 → 0|
|bvh/LAB/S4|79|79 → 0|0|3.56|79|0 → 0|
|bvh/LAB/S5|79|79 → 0|0|2.05|79|4 → 0|
|bvh/LAB/S6|79|79 → 25|25|20.54|79|2 → 0|
|bvh/LAB/S9|79|79 → 0|0|7.72|79|0 → 0|
|bvh/LAB/S10|77|19 → 0|0|1.84|19|1 → 0|
|bvh/MasticCultivation/S01|43|41 → 9|9|166.78|56|35 → 0|
|bvh/MasticCultivation/S02|28|28 → 5|5|220.72|24|2 → 0|
|bvh/SlikWeaving/S01|297|297 → 0|0|4.77|297|56 → 0|
|andy/2274|15|0 → 0|0|5.69|1118|0 → 86|
|andy/3327|15|1 → 7|0|542.83|1389|0 → 81|
|andy/5319|14|1 → 1|1|15.73|1654|0 → 98|
|andy/5521|15|1 → 7|1|894.51|959|0 → 13|
|andy/8410|15|0 → 0|0|7.60|885|1 → 35|

[54 条剩余告警动作与 313 个未收敛帧的逐条表](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/diagnostic_tables.md)；[完整告警窗口及掩码](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/remaining_force_alarms.json)；[未收敛帧和 MCS 复检账本](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/unresolved_ledger.json)；[旧索引配对采样账本](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/sampling_comparison.json)。

`MCSWS01G01R06` 的 **第 305 帧（0-based）已收敛**：PG `2.43e-7`，最大体段位置误差 `42.56 mm`，最大坐标步长 `2.253°`；306 帧步长 `1.931°`。303–308 帧均 `status=1`、热启动有效、源断口为 false，未伪造断口隐藏旧 305/306 分支问题。不过该动作其他帧仍有 ID 告警，不能称整条动作已清警。

剩余尖峰反映段内问题仍存在。例如 Andy/5521 最大告警采样处，源掩码变化触发重置的帧未收敛、后续帧回退冷初始化，差分全部位于同一短连续段内；它不是跨已识别断口差分的伪峰。上述同现关系是事实，尚未单因素证明初始化、多解分支与数值差分各自的贡献，不能通过残差再切段。

## 域、足高、因果与保全

每个演员均保留 `knee_below_140` / `knee_at_140`、所有自由坐标内部域，以及固定旧 v3 膝域/站立集合的独立行；不能把“膝未到 140°”写成全部关节均未触边。Mastic S01/S02 验证触膝上限分别为 9,171/37,522 与 6,079/11,113 帧。域标签是目标数值坐标状态，无观测占位另列 `status=-1`，不是源人体真值。

站立足高按原冻结足部几何与世界 Y 轴读取，保留原地面基准；同时报告足底代理高度/水平误差、实际源/目标代理世界高度，以及自身和固定 v3 站立集合。没有拟合地面、趾接触或质心真值，足底代理不授予真实接触资格。完整定义和逐演员数据在各 `foot_proxy_definition.json`、`audit/result.json` 与发布摘要中。

全帧原生位置读回最大差 **2.8422e-14 m ≤1e-10 m**；旋转矩阵最大差 `4.5519e-15`；坐标域满足率 100%，锁定坐标移动为 0，原膝耦合保持一致。源断口共 17,849 个，与 `4c9a187a` 冻结事件逐条相同。状态机只接受当前到达帧；16 演员的未来扰动测试及全帧历史账本确认未来读取为 0，无跨动作记忆。无观测不求解，重入安全初始化；来源连续的 `status=0` 仍按旧确定性规则回退，不按残差切段。

使用登记 Python 3.11.15 / OpenSim 4.6 / NumPy 2.4.6 / SciPy 1.17.1，数值库单线程、未安装包。冻结 v3 的 **6,926/6,926** 项及合计 **8,324** 项允许访问的旧资产全部哈希不变；16 套模型/附着/局部架引用的路径与哈希也与 v3 完全相同。9 位 Held-Out 未加载或重哈希，继续按封存登记与访问守卫保护；未触及禁入演员、5319/S2T2、留出任务内容、plans、master 或 OpenCap/Han/Grand Challenge 文件。

相关回归 **315 项通过**（旧作用域 233 + 新增 82）；掩码污染、缺失/重入、无观测、段内差分、未来帧不影响当前、16 Dev 准备度、9 Held-Out 封存、7-hash 失效和直接/传递依赖均覆盖。旧目录完整性测试在新注册表生成前曾失败，生成后保持原断言复测通过，初始失败记录保留。未声称未限定全仓 pytest 通过；既有缺包/封存边界保持不变。

实际 HTTP 200，页面脚本 **19 项通过**，19 条可见证据链接逐一验哈希；12 个缺失/篡改场景（含相同大小和 mtime 的篡改）均 503，恢复后 16 ready。30 秒刷新保留。看板准备度是冻结模型/身份/读回就绪，不是逐姿态精度或动力学资格。`A_qualified=false`、`k2_0_allowed=false`、`inertia_verified=false`、`force_eligible=false` 继续保留。

执行偏差披露：首轮曾误加一个新的未分段 ID 诊断对照，违背“仅段内差分”要求；已停止并将整轮不完整产物标为废弃，删除该诊断后从头重跑了全部正式轨迹。没有复用废弃数值或据此调参，源阈值、G1、初始化和几何前后完全相同；正式预登记之后未变更。废弃原件及修正记录仍留外盘供审阅，不计入正式结果。

## 证据与交接

- [运行登记与预注册](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/registration.json)；[协议收据](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/preregistration_receipt.json)；[环境](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/environment.json)。
- [外盘完整产物索引](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/artifact_index_v3_1.json)；[完整配对汇总](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/paired_summary.json)；[配对分母核验](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/paired_denominator_validation.json)。
- [前后保全](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/final_preservation.json)；[两层门禁](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/two_layer_gate_v3_1.json)；[测试](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/regression_result.json)；[HTTP 故障验收](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/http_check_final/result.json)；[活态服务验收](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/live_dashboard_validation.json)。
- [执行偏差与全量重跑记录](/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh/audit_policy_correction.json)。
- [Git 紧凑摘要](/home/heinrich/MorionGen-k2-handoff/develop_logs/notes/20261128_s6_v3_1_continuity_refresh.summary.json)；[v3.1 注册表](/home/heinrich/MorionGen-k2-handoff/config/evalkit_osim_alignment_v1/k_actor_registry_v3_1.json)；[v3.1 契约](/home/heinrich/MorionGen-k2-handoff/config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v3_1.json)。
- 外盘运行根：`/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh`。所有轨迹、模型导出读回副本、大表与日志仅在此；Git 无二进制产物。

提交后停在当前分支等待审阅与双分支合流；本轮没有启动 8 基线 K2.0 降质拟合，也不作下一轮阈值或几何修复。
