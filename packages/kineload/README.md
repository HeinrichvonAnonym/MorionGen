# kineload v1

Independent, additive orchestration of frozen Protocol D v2 and CARBON. This package does not replace or edit `evalkit/run.py`. Scientific gates are reported, never used to tune parameters or choose replacement trials.

## Run

Use the existing OpenSim Python 3.11 environment on Linux. The runner requires bubblewrap, strace, and a user systemd manager supporting cgroup v2. It sets `MemoryMax=6000000000`, `MemoryHigh=5500000000`, `MemorySwapMax=0`; page rounding may report a slightly smaller effective limit.

```bash
python -m pip install -e packages/kineload
kineload list-modules
kineload run --config packages/kineload/examples/han_s001_walk.json --out /absolute/new/run
kineload run --config run.yaml --out /absolute/new/run --set runtime.workers=2
kineload aggregate '/absolute/runs/*/run_ledger.json'
```

The repository shim is `python/scripts/kineload_cli.py`. Installing with another Python does not change the numerical worker interpreter, which is explicitly configured under `runtime.python`.

```python
from kineload import run, RunConfig, aggregate_ledgers
ledger = run(RunConfig.from_dict(configuration), '/absolute/new/run')
report = aggregate_ledgers(['/absolute/new/run/run_ledger.json'])
```

An existing output directory is refused. Retry in a new directory. Each stage uses an isolated process with a single `fork()` child; the child commits its result then calls `os._exit()`. The supervisor contains no OpenSim objects. Independent modules can execute concurrently up to `runtime.workers` (1–4); heavy modules share one semaphore.

## Configuration and assets

`ActorSpec`, `MotionSpec`, `XSpec`, `ModuleSpec`, and `ExternalLoadSpec` are dataclasses in `kineload.specs`. JSON and safe YAML share the same validation. `--set` accepts JSON values, dotted dictionary keys, and numeric list indices. Unknown top-level fields fail; use `extensions` for application metadata. Frozen v1 scientific overrides must equal their registered values.

Missing mass is 75.337 kg with `template_default` provenance. Protocol D calibration accepts only the registered Dev roster and exact calibration motions. `prebuilt_assets` and `template_scaled` are explicit alternative modeling modes, not claims of new Protocol D calibration.

The actor asset manifest supplies hash-pinned `model_contract` and optional `source_registration`, plus `head_neck_attachment` and `shoe_geometry` as needed. Prebuilt assets may supply `freeze` and `mx_receipt`; these must agree with the declared models. A certified Han C3D source requires the matching source registration and original actor freeze when using prebuilt assets. Generic canonical inputs need no historical source registration.

Template mode requires `template_model`, `template_mapping`, `head_neck_attachment`; optional `template_segment_lengths_m` supplies the rulers for symmetric `femur`, `tibia`, `humerus`, and `radius` overrides. Template mappings and attachments must belong to the supplied template. Height applies a uniform scale when given; explicit segment overrides replace their symmetric segment scale. M_X changes mass/inertia only. `muscle_strength_scale` is reserved at 1.0.

`runtime.read_paths` is a file allowlist. Directories are rejected. Runtime libraries and frozen source/config trees are mounted read-only; source datasets are exposed only through declared files. Legacy M1/M2 metadata and M3's model cache are mapped into a private filesystem. The M3 writable cache alias maps only to this run's `compat` directory; its historical host directory is never written.

## Input contracts

- `canonical_npz`: `time[N]`, `frames[N,15,4,4]`, `position_valid[N,15]`, `rotation_valid[N,15]`; optional `source_break[N]`. Order is the frozen `CANONICAL_BODIES`. Positions are meters, time seconds, rotations SO(3). Z-up is explicitly converted to canonical Y-up. Missing observations remain masked.
- `rot6` / `pos2`: the existing S7 representation groups, **not** an invented six-number rotation encoding. Set `motion.extensions.input.adapter` to the registered decoder and `.files` to explicit `{path, sha256}` references, including `source_path`. The frozen decoder handles source charts.
- `c3d`: authorized Han C3D, bound to its certified A states/masks. Those frozen observations are reused; actor calibration, K, X, and muscle dynamics run anew.
- `bvh`, `smpl`, `osim_mot`: declared/reserved; no adapter is registered in v1. They fail explicitly before numerical execution.

`has_head_rotation=False` returns M3 `not_applicable` before its config/model/backend is loaded. The module reports zero file opens; parent ledger serialization is outside this module contract. When M3 is the only enabled module and X is disabled, even the motion payload is not opened.

## External loads and gates

X v1 records `edge_trim_seconds=0.20` explicitly in the configuration and ledger.
Without an upstream `eligible[N]` mask on the input motion clock, scoring excludes
`round(0.20 * fps)` frames at each end of every continuous valid segment (50 per
side on the 250 Hz X grid). A supplied mask is preserved and intersected with
finite numerical support, without a second trim. Short segments can have no
eligible frames. Stage receipts disclose `total_frames`, `eligible_frames`, and
the effective policy. Full-duration raw X arrays remain available; the unchanged
M1/M2 solvers use frozen `boundary_hold_fill_250hz` for their OpenSim force files,
and hold-filled boundary frames never enter scoring.

The v1 X plugin accepts one bilateral predicted or measured foot channel, ordered `calcn_l, calcn_r`, in the ground frame. Wrench order is `[Fx,Fy,Fz,Mx,My,Mz]`, with moments about the world origin; units N/Nm. Measured NPZ files supply `time`, `wrench_6d[N,2,6]`, `valid[N]`, and `source_break[N]`. They must already follow their declared measurement preprocessing; the adapter adds no hidden external-load filtering. `zero_foot` selects M2's frozen ablation; M1 keeps the normal foot channel.

Hand/object/seat/custom channels retain their declarations and are never silently injected or ignored. Unsupported channels produce explicit statuses. M3's kinematic calculation can proceed independently; it never claims to consume J foot forces.

M1 uses 50 Hz, `x42_sos10`, 1.0 Nm reserve. M2 uses seven-segment FBLS scaling, 24-marker IK, 19 couplers, 10 Hz/lp10. M3 uses 25 Hz/lp6, rhythm 0.05 and reserve 0.1 Nm. Gate conditions and the M3 absolute-reserve fallback reproduce the frozen implementation.

Before X differentiation or M1 coordinate resampling/filtering, the adapter
unwraps `pelvis_tilt`, `pelvis_list`, and `pelvis_rotation` in radians. Each
`source_break` and invalid/unobserved frame ends a continuous segment. Axes
without a jump greater than π retain their exact input bits. Published
`kinematics/kinematics.npz` is never changed by this operation.

X uses an exclusive run-local model copy with only these three coordinate
ranges set to `[-1000, 1000]` and default clamping disabled. M1 uses the same
relaxation only when a wrap occurs or a root angle exceeds its original range;
otherwise its run-local copy is byte-identical to the frozen model. M1 checks
native, resampled and frozen-filtered angles, including filter overshoot. This
conditional policy preserves exact no-wrap assembly/SO results and is recorded
as `pelvis_model_relaxation_applied` with per-stage range checks. The original
model and its contract remain unchanged; the X adapter validates the
original contract before creating the runtime copy. `run_ledger.json` records
`pelvis_euler_unwrap_applied` and per-axis `pelvis_unwrap_jump_count` in
`stages.x.data`, `stages.m1_lower80_v1.prepare.data`, and the M1 module's plugin
metadata, together with both model hashes. Zero counts mean the continuity
policy was checked without changing angles. M2/M3 frozen kernels are unchanged.
M1's patellofemoral beta lookup retains the original model: changing root ranges
also changes OpenSim assembly conditioning. A private binding supplies that
lookup's original model while ID/SO use the runtime copy; the frozen function's
code and module globals remain unchanged. The ledger names this coupler model.

`status=ok` means a calculation completed; `gate.passed` is the scientific validity result. Failed gates retain all eligible metrics. X_Tip reports frozen residual metrics and geometry diagnostics. A full motion without a matching frozen window/score registration is not assigned a fitted classification threshold.

## Ledger and extension points

Optional `ergo_rula_reba_v1` (`family="ERGO"`, `version="1"`) adds a pure
posture comparison layer. It depends only on K, reads the current M_K acromial
and hip joint centers instead of `neck_c`, and reports every native frame's
RULA/REBA interval plus coverage and four class fractions. It reuses the pinned
20261105 r3 tables/thresholds. Missing neck/wrist inputs remain unknown instead
of r3's historical excluded-minimum convention; locked wrist coordinates are
never observations. Its gate describes available observations, not acceptable
posture, and no X or muscle gate controls it.

External hand/object channels inform ERGO independently of native force-kernel
support. `ground_only` without declared hand/object/other support loads means
known 0 kg. Explicit `constant_mass_kg` values use the load bands in the
[Cornell RULA worksheet](https://www.ergo.human.cornell.edu/Pub/AHquest/RULAworksheet.pdf)
and [Cornell REBA worksheet](https://ergo.human.cornell.edu/Pub/AHquest/Cornell_REBA.pdf);
unknown duty cycle, shock and coupling retain score intervals. Dynamic wrenches
are not converted to mass. Missing load evidence remains unknown. Geometry,
observability and load assumptions appear in the result's `extensions.plugin`.

`examples/han_s001_rot6_demo.json` and `examples/han_s001_pos2_demo.json` use
the existing h001 ARDY/MotionLCM **Dev format exports of optical observations**.
They are explicitly not samples from model inference. Both use the frozen
Phase 1 han/s001 prebuilt models. The pos2 M3 config is intentionally unavailable
to exercise L4; that does not prevent ERGO from producing posture intervals.

Final `run_ledger.json` and `summary.md` are exclusive creations. The ledger records code and input hashes, commits, actual inputs, both metric views, gates, resource limits, and syscall audit receipts. Scientific artifacts and scratch/native outputs are kept beneath the new run directory. Native transient files may be overwritten within their own disposable work directory; published ledger artifacts are immutable.

Aggregation groups X identity, module/version, impact/support, scientific configuration fingerprint, representation, and units. Each run contributes one record; missing metrics are not zero-filled. Applicable attempted modules form the gate-rate denominator; disabled/dependency-skipped and not-applicable modules are separately counted. Duplicate run IDs with different content fail. Extra namespaced fields are retained.

Register `Plugin` descriptors using `ModuleRegistry`, `XRegistry`, or `InputAdapterRegistry`; entry-point groups are `kineload.modules`, `kineload.x_kernels`, and `kineload.input_adapters`. Module plugins can override `validate_config`, provide optional `prepare_backend` (returning task-local compatibility mounts), and return `metrics`, `gate`, `artifacts`, optional `metric_units`, `injected_channels`, and `reason`. A new module needs no Runner or aggregator branch. Backend dependencies must be available in the declared worker environment. Plugin source files and imported frozen code are recorded in receipts.

M2/M3 noise references come from the hash-pinned, non-sealed CARBON Dev summary and are selected by matching support/cohort and representation. They are historical reference precision, not a new estimate for Protocol D v2. Missing M1 precision is explicit null. Unknown `support_regime=auto` stays `unknown` unless authorized metadata declares it.

## Validation

```bash
PYTHONPATH=packages/kineload/src /home/heinrich/.local/share/opensim-api/bin/python -B -m pytest packages/kineload/tests -q
```

Unit tests use synthetic inputs for forbidden-path scenarios and exercise native filesystem isolation. The real demo is fixed to Han s001 walk_1 and its three registered calibration motions. No held-out run, baseline task, or paused Phase 2 checkpoint is resumed.

The approved pelvis-unwrapping safeguard passed 119 tests (92 original + 27 new).
`smoke_unwrap_rot6_retry2` reuses the signed `demo_dev_006_rot6_retry1` configuration:
all 86 core arrays and all K/X/M1/M2/M3/ERGO metrics are exactly identical, all four
gates pass, and the K NPZ SHA256 is unchanged. All three unwrap counts are zero;
M1 selects the byte-identical frozen-range runtime copy. Peak memory is
328,060,928 bytes, with zero sealed-path accesses or writes outside the run.
[The validation record](UNWRAP_VALIDATION.json) binds the smoke comparison,
source-boundary checks, 119-test receipt and rebuilt/installed wheel hashes.
