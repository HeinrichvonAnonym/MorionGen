"""EvalKit architecture ②: independent native angular and bounded K channels.

No R, per-clip geometric fit, ergonomic load assumption or downstream X compute
is accepted here. Unobservable angles are NaN with masks, never zero errors.
"""
import encodings.cp437
from pathlib import Path
import numpy as np
from .core._io import read,asset,write_new,verify_asset
from .core.k2_fixed_actor import load_capability,FixedActorSolver,RuntimeReadSeal,ROTATION_METHODS,domain_diagnostic
from .core.handoff_contract import FLAGS,HandoffRejected
from .core.s7_metrics import native_readback
from .core.continuity_projection_v3_1 import audit_history
from .s7_formats import decode,public_mapping,native_public_readout,arrays


def fit_fixed_actor(*,D,capability,protocol,actor_id,window_id,method,output,native_inputs=(),settings=None):
    cap=load_capability(capability,actor_id=actor_id,window_id=window_id,method=method,protocol_ref=protocol)
    cfg=read(protocol);out=Path(output).resolve()
    if not out.is_relative_to(Path(cfg['output_root']).resolve()):raise HandoffRejected('registered_external_output_root_required')
    cap.check_output(out)
    if method in ROTATION_METHODS and not native_inputs:raise HandoffRejected('native_declared_rig_required_for_angular_channel')
    solver=FixedActorSolver(cap,method,settings)
    reads=[D['path']]+[r['path'] for r in native_inputs]
    with RuntimeReadSeal(reads) as seal:
        record=arrays(D)
        if set(record)!={'time','frames','position_valid','rotation_valid'}:raise HandoffRejected('D_only_schema')
        if native_inputs:
            decoded,meta=decode(method,native_inputs)
            if any(not np.array_equal(decoded[k],record[k]) for k in record):raise HandoffRejected('native_and_D_identity_mismatch')
            channel=native_public_readout(decoded,public_mapping(meta,method),method)
        else:channel=dict(features={},geometry=domain_diagnostic(record),scope='position-only geometric channel; no full axial rotation')
        parts=[solver.step([window_id],{k:v[i:i+1] for k,v in record.items()}) for i in range(len(record['time']))]
    solver.close();trajectory={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    trajectory.update(time=record['time'],coordinate_names=np.array(solver.projector.fk.names))
    out.mkdir(parents=True,exist_ok=False)
    native=native_readback(solver.projector,trajectory,out)
    np.savez_compressed(out/'mechanical_projection.npz',**trajectory)
    np.savez_compressed(out/'native_kinematics.npz',time=record['time'],**channel['features'],**channel['geometry'])
    return read(write_new(out/'evalkit_kinematics.json',dict(mode='k2_0_fixed_actor',actor_id=actor_id,window_id=window_id,method=method,
        native_kinematics=asset(out/'native_kinematics.npz'),native_scope=channel['scope'],native_knee_clipping=False,
        mechanical_projection=asset(out/'mechanical_projection.npz'),mechanical_domain='original Rajagopal2023; knee <=140; subtalar locked',
        frozen_capability=capability,seven_hash_cache_identity=cap.identity,native_readback=native,history=audit_history(trajectory),
        input=D,reference_reads=0,read_allowlist=sorted(set(e['path'] for e in seal.opens)),
        runtime_geometry_updates=0,fallback_to_legacy=False,downstream_X_computed=False,ergo_load_and_grip_assumptions_not_fabricated=True,**FLAGS)))
