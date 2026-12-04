"""Independent S7-1 native FK, declared public formulas and codec acceptance."""
from pathlib import Path
import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core import osim_compiler as compiler,canonical_features,certification
from motiogen.evalkit.alignment.s7_formats import decode,public_mapping,native_public_readout,POSITION_METHODS

ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'


def audit_route(row,out):
    D,meta=decode(row['method'],row['native_inputs']);dest=out/'conversion_audit_v3'/row['route'];dest.mkdir(parents=True,exist_ok=False)
    mapping=public_mapping(meta,row['method']);values=native_public_readout(D,mapping,row['method'])
    np.savez_compressed(dest/'public_features.npz',time=D['time'],**values['features'],**values['geometry'])
    result=dict(route=row['route'],frames=len(D['time']),outside_domain_frames=int(values['geometry']['outside_musculoskeletal_domain'].sum()),
        native_feature_clipping=False,public_features=asset(dest/'public_features.npz'),no_K_fit_used=True)
    if row['method'] in POSITION_METHODS:
        assert not D['rotation_valid'].any()
        result.update(status='passed',native_fk='not_applicable_position_only',rotation_observed=0)
        return write_new(dest/'result.json',result)
    rig=meta['rig'];parents=tuple(rig['parents']);rest=np.array(rig['neutral_joints']);names=tuple(rig['names'])
    offsets=np.array([np.zeros(3) if p<0 else rest[j]-rest[p] for j,p in enumerate(parents)])
    sk=compiler.FixedSkeleton(names,parents,offsets,('XYZ',)*len(names))
    model=compiler.compile_model(sk,dest/'native_rig.osim',actor_id='virtual/S7/'+row['route'],
        geometry_evidence=dict(status='passed',reference_origin='frozen_native_asset',assets=[meta['rig_ref']],
            scope='explicitly declared kinematic input rig; not anatomical geometry'),world_up='Y')
    R=meta['fk_rotations'];local=np.stack([R[:,j] if p<0 else R[:,p].transpose(0,2,1)@R[:,j] for j,p in enumerate(parents)],1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        q=Rotation.from_matrix(local.reshape(-1,3,3)).as_euler('XYZ').reshape(len(R),len(names),3)
    P=meta['native_positions'];root=P[:,0]
    check=compiler.check_native_fk(model,q,root);T=compiler.evaluate_native(model,q,root)
    # CHOIS has two extra hand points outside its 22-rotation body channel.
    positional=P[:,:len(names)]
    discrepancy=float(np.max(abs(T[...,:3,3]-positional)))
    if check['status']!='passed' or discrepancy>1e-10:raise ValueError('D declared rig / native FK mismatch: '+str(discrepancy))
    write_new(dest/'public_mapping.json',mapping)
    # Native pose formula reexpression is checked under an independent world
    # rotation. Its numerical tolerance is the frozen public formula tolerance.
    G=Rotation.from_rotvec([.31,-.22,.17]).as_matrix();moved={k:v.copy() for k,v in D.items()}
    moved['frames'][...,:3,:3]=G@D['frames'][...,:3,:3]
    moved['frames'][...,:3,3]=D['frames'][...,:3,3]@G.T+[2.,-1.,.7]
    other=native_public_readout(moved,mapping,row['method'])['features'];error=0.
    for key,value in values['features'].items():
        delta=other[key]-value
        if not key.endswith('_matrix'):delta=(delta+180)%360-180
        error=max(error,float(abs(delta[np.isfinite(delta)]).max(initial=0)))
    if error>1e-8:raise ValueError('Frozen public formula tolerance exceeded')
    result.update(status='passed',native_fk=check,declared_position_max_m=discrepancy,world_formula_max_error_deg=error,
        mapping=asset(dest/'public_mapping.json'),stock_mesh_FK_claim=False,
        DART_channels='independent output points versus declared parameter-rig FK; stock SDK discrepancy remains a separate historical disclosure' if row['method']=='dart' else None)
    return write_new(dest/'result.json',result)


def main():
    cfg=read(asset(CFG/'s7_k2_fixed_actor_v1.json'));out=Path(cfg['output_root']);converted=read(asset(out/'conversion_acceptance_v2.json'));rows=[]
    assert converted['conversion_gate_passed'] and len(converted['records'])==256
    failures=[]
    for ref in converted['records']:
        row=read(ref);path=out/'conversion_audit_v3'/row['route']/'result.json'
        try:
            result=asset(path) if path.exists() else audit_route(row,out);rows.append(result)
            print(row['route'],'passed',flush=True)
        except Exception as e:
            failures.append(dict(route=row['route'],error=type(e).__name__+': '+str(e)))
            print(row['route'],failures[-1]['error'],flush=True)
    write_new(out/'independent_conversion_acceptance_v3.json',dict(routes=256,passed=len(rows),failures=failures,records=rows,
        accepted=len(rows)==256 and not failures,fit_routes_started=0))
    if failures:raise SystemExit('Independent conversion gate failed; fitting remains blocked')


if __name__=='__main__':main()
