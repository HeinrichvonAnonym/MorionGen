# Phase 2 complete — await final human review

**COMPLETED_AWAIT_FINAL_REVIEW**, 2026-12-03. The user explicitly resumed after shutdown. All twelve authorized actor pipelines, final tests, reports, access auditing and asset sealing are complete. No numerical job remains running. Do not automatically restart or extend the experiment.

## Authoritative records

- Workspace `/home/heinrich/MorionGen-protocold-v2`, branch `codex/protocol-d-v2`; scientific freeze `29636538`; execution code `0279b9412fa7f0c9ea0af8c223411b80bc830045`.
- Run `/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_protocol_d_v2/phase2_2Ccz45GL`.
- `docs/validation/protocol_d_v2/phase2_delivery.json` binds the final report, visual walls, audits, tests, fsync receipt and delivery manifest with SHA256 hashes. `phase2_reverification.md` explains the results and regressions.
- Main report `phase2_report.html`; machine summary `phase2_summary.json`; full hashes `delivery.json` (SHA256 `470c4bcf67812afe9d032987467f71ea2038bb50de86faca1219c11a0dab7b37`).
- Final numerical service `pdv2-phase2_2Ccz45GL-1796286761429483390.service` and report/sealing service `pdv2-phase2_2Ccz45GL-1796304285136966958.service` exited successfully and are inactive.

## Completed evidence and retained failures

- 708 validation motions / 1,841,777 frames; 669 executable / 720 planned stress fits. Historical missing windows and the unavailable PRIMAL export remain missing.
- All 1,134 available X-Tip cases computed, with 324 originally unavailable cases retained in the 1,458 planned denominator. Exact accepted Dev thresholds were used; no regression-cohort fitting.
- Structural gates 12/12. Raw stature: s003 −5.4746% FAIL, s005 −0.5712% PASS, s007 −5.6316% FAIL; nine actors lack independent stature. No automatic transfer of the Dev waiver.
- K has zero unresolved solver frames, but position RMS increases for 9/12 actors and rotation RMS increases for 9/12. Native FK tolerance remains unchanged.
- Han lp10 residual torque improves for 127/127 scorable paired motions; unscorable sources and unknown source-frame denominators remain recorded. X4.1 and X-Tip have mixed regressions, including high miss rates at frozen Dev thresholds. See the review document; do not claim universal improvement or promote X qualification.
- 31 fresh adapter tests passed; the original 45 Dev tests are bound historical receipts, not rerun tests.
- 6,791,378 strace lines across 18 completed numerical/report traces: zero actual forbidden-path syscalls, outside-output writes, validation-before-freeze events or unexpected denials. One legacy config reference was blocked before filesystem access. The sealing scan excludes its own trace to avoid self-reference.
- Aggregate hard memory cap 6 GB, high limit 5.5 GB, swap zero, maximum two numerical workers, BLAS one thread. Numerical sampled peak 5,500,252,160 bytes; OOM and OOM kills zero. Finalizer resources were separately verified.
- 16 HTML pages and 155 local links checked with zero broken links. Final fsync covered 17,983 files and 5,230 directories, with no skipped symlinks.

## Boundaries for any later instruction

This remains **Post-bugfix Zero-tuning Regression Re-verification**, never a second blind test. Only the exact KX2-B three and KX2-A nine actors in `authorization.json` were authorized. Parameter changes and qualification promotion remain zero. Stop for final human review.

Never inspect or reuse abandoned `phase2_gk1v78ss`. Main checkout, CARBON checkout/M2/M3 outputs, external Benchmark held-out task rows, Grouvel and LAAS remain forbidden. No authorization for external benchmark unsealing has been given. Historical outputs are read-only; new work requires append-only outputs and the same resource safeguards.

The shutdown checkpoint (`shutdown_checkpoint_1796281763479237326.json`, SHA256 `ceb45389284776967e376a28379180651a7bf1d42162c934982a5f1ea89a8638`) and `shutdown_saved.json` remain historical evidence of the completed pause/resume. They no longer describe the active status. The stale `RESUME_AFTER_SHUTDOWN.md` inside the immutable run is likewise historical; use the final delivery record instead. Do not rerun `batch_resume` merely because those older receipts say PAUSED.
