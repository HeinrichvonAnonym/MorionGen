# Phase 2: Post-bugfix Zero-tuning Regression Re-verification

The user authorized KX2-B (Han s003, s005, s007) and the original nine KX2-A actors on 2026-12-03. This is post-bugfix regression re-verification, **not a second blind test**. The numerical freeze remains commit `29636538`; the Round 3 calibration and accepted Phase 1 numerical implementation hashes are verified before each actor stage.

The earlier incomplete `phase2_gk1v78ss` run was abandoned at the user's request after an external OOM. No assets from that directory are reused. The clean run is:

`/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_protocol_d_v2/phase2_2Ccz45GL`

The Phase 2 adapter changes actor authorization, registrations, output paths and denominator reporting. It binds the original calibration, native K, stress K and proxy functions without changing their code objects. X4.1 propagation and the X-Tip numerical loop have AST parity tests against the accepted Phase 1 implementation. Han mass/height metadata are separately bound for normalized dynamics, never supplied to anatomical scaling. Original Dev entry points remain closed to this cohort.

X-Tip scoring uses the exact accepted Phase 1 Dev clean95 decision thresholds; missing Dev thresholds remain unverifiable. No quantile or LOAO threshold is fitted to the regression cohort. AUROC retains the original paired-window calculation.

The original registered denominator is 708 validation motions / 1,841,777 frames. The 30 planned stress windows have two historical missing Han windows; one historical PRIMAL export is also unavailable. Thus 669 of 720 B/C-old/C-new fits are executable. X-Tip retains the frozen nonflat exclusion and uses the original windows, without selecting by new outcomes: 1,458 planned cases, 1,134 executable, 324 unavailable due to original missing windows.

Historical solver configs contained absolute CARBON checkout paths. A narrowly registered IO relocation binds only named config files to SHA256-identical copies in the isolated worktree; config bytes, expected hashes and original validators are unchanged. Initial attempts were blocked before filesystem access and retained. Unexpected denials still fail the final audit; any forbidden syscall fails independently of this blocked-attempt classification.

All twelve actor pipelines completed after the user-authorized shutdown/resume. Final adapter tests passed **31/31**; the prior 45 Dev tests are bound historical evidence, not another 45 tests executed in this cohort. Round 3 and Phase 1 scientific source hashes remain unchanged.

Structural gates passed **12/12**. Raw independent stature errors are s003 **−5.47% FAIL**, s005 **−0.57% PASS**, s007 **−5.63% FAIL**; the other nine actors have no independent stature annotation. Thus the recorded combined gate is 10/12, including nine height-unavailable actors. The Dev stature waiver is not an automatic waiver for these actors. No correction or tuning was applied.

## Results requiring final human review

The complete 708-motion / 1,841,777-frame new/old K comparison has zero unresolved solver frames on both sides. Position RMS increased for 9/12 actors, and rotation RMS increased for 9/12; the full table retains these regressions. Native FK maximum position/matrix discrepancy is 7.11e-15, below the unchanged 1e-10 tolerance. M_K versus mass-only M_X native FK discrepancy is zero.

Han lp10 closure uses the intersection of old/new qualified frames. All **127/127 scorable motion pairs** have lower residual torque; all 162 source records, including 35 without scorable paired closure and one unknown source-frame denominator, remain recorded.

| Actor | Common frames | Torque RMS old → new (BW·H) | Lower torque / scorable motions | Native K position RMS old → new (mm) |
| --- | ---: | ---: | ---: | ---: |
| han/s003 | 128,656 | 0.024389 → 0.015289 | 53/53 | 43.919 → 44.791 |
| han/s005 | 104,522 | 0.029133 → 0.008837 | 48/48 | 34.399 → 35.615 |
| han/s007 | 60,526 | 0.044025 → 0.012787 | 26/26 | 36.472 → 41.755 |

Native X4.1 J per-foot force-vector RMSE (BW), pooled by scored frame count, changes as follows: s003 0.251538 → 0.252147 (slightly worse), s005 0.180193 → 0.143254, s007 0.178265 → 0.148852. L improves for all three in this native metric. Paired propagation J force residual improves for all three, but s007 L propagation residual rises from 0.094969 to 0.112433 BW. These are distinct diagnostics and must not be collapsed into an all-metrics improvement claim.

All 1,134 available X-Tip cases computed; 324 originally unavailable cases remain in the planned denominator of 1,458. All 1,152 statistical rows use frozen Dev thresholds. For the `all_registered`, `J`, `joint6` comparison (seven original flat windows), the eight defect types show:

| Cohort | AUROC improved / tied / degraded | Mean frozen-threshold FN old → new |
| --- | ---: | ---: |
| R_K | 0 / 2 / 6 | 92.86% → 69.64% |
| position_only | 8 / 0 / 0 | 51.79% → 98.21% |
| six_rotation | 0 / 0 / 8 | 7.14% → 96.43% |

FN here is the unweighted mean across the eight registered defect types, each evaluated on the same seven windows. The elevated frozen-threshold miss rates are retained for final review; no threshold was fitted to repair them. Higher AUROC does not imply an improved operating point at the frozen threshold.

KX2-A proxy audits cover all 1,218,777 native frames for geometry/COM, with the unchanged registered sampling for dynamics. Dynamic computations have zero numerical failures; derivative-unavailable samples remain separate. Actual contact, measured-load closure and actual tipping remain unverifiable for these nine actors.

The main delivery entry is `phase2_report.html`, with `phase2_summary.json`, three actual-VTP visual walls, per-actor/Han reports, `X_Tip_regression_statistics.json`, `access_audit_final.json`, resource receipts and `delivery.json`. Results await final human review; completion is not a scientific acceptance or qualification upgrade.

The completed numerical/report process audit covers **6,791,378 strace lines in 18 traces**, including children. Actual forbidden-path syscalls, writes outside task output, validation-before-freeze events and unexpected denials are all zero. One legacy config reference was blocked before filesystem access and remains recorded. The current sealing scan excludes its own trace to avoid self-reference. Completed numerical resource monitors show a sampled peak of **5,500,252,160 bytes**, zero hard-limit events and zero OOM/OOM kills; the kernel enforces the aggregate 6 GB cap and zero swap independently of sampling.

## Resource and access boundaries

- `scripts/run_protocol_d_v2_phase2_limited.sh` runs the entire process tree in a cgroup with `MemoryMax=6000000000`, `MemoryHigh=5500000000`, `MemorySwapMax=0`. The Python entry refuses an unlimited cgroup or multithreaded BLAS.
- At most two numerical workers; the launcher defaults to one. After a single-worker 32-motion pilot remained below 0.8 GB with zero memory-limit/OOM events, the clean full K/X pass uses two under the same aggregate 6 GB hard cap. The incomplete pilot is retained and recomputed. One-second resource logs and per-stage cap receipts are retained.
- Python authorization precedes path resolution; BVH archive members are checked individually. Whole-process `strace -f` includes numerical subprocesses.
- Main checkout, CARBON checkout/output, external Benchmark held-out task rows, Grouvel and LAAS remain forbidden.
- Outputs are append-only. Failures are retained. Source quarantine handling accepts only the original KX2-B contradictory-float metadata condition for an already quarantined motion without K; unexpected implementation failures stop the stage.

Reproduction requires a new output directory and the same written authorization. Run from the isolated worktree:

```bash
export PDV2_RUN=$(mktemp -d /media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_protocol_d_v2/phase2_XXXXXXXX)
PDV2_WORKERS=1 bash scripts/run_protocol_d_v2_phase2_limited.sh inventory prepare panel_prepare xtip_prepare xtip_scoring_prepare solver_preflight tests batch_models walls batch_full
# After all numerical stages finish, review failures and run:
PDV2_WORKERS=1 bash scripts/run_protocol_d_v2_phase2_limited.sh tests report finalize
```

The task stops after Phase 2 delivery, awaiting final human review. It grants no anatomical-bone truth, inertia verification or X qualification merely from structural or numerical success.
