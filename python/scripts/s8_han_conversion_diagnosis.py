"""Read-only attribution of a rejected Han export; never changes an input rig."""
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.core.han_kxdev_access import install_seal
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from motiogen.evalkit.alignment.s7_formats import arrays,decode,public_names,SEGMENTS
from s8_han_prepare import OUT


def main():
    install_seal();gate=read(asset(OUT/'conversion_gate.json'));assert not gate['accepted']
    result=[]
    for ref in gate['records']:
        row=read(ref);D,meta=decode(row['method'],row['native_inputs']);z=arrays(row['offline_reference'])
        delta=D['frames'][...,:3,3]-z['A_frames'][...,:3,3];valid=D['position_valid']&z['position_valid']
        arm_ids=[CANONICAL_BODIES.index(n) for n in ('LUpperArm','LForearm','LHand','RUpperArm','RForearm','RHand')]
        other=[i for i in range(15) if i not in arm_ids];squared=np.sum(delta**2,axis=-1);total=squared[valid].sum()
        r=dict(route=row['route'],actor_id=row['actor_id'],family=row['family'],method=row['method'],frames=row['frames'],
            D_minus_R_A=row['D_minus_R_A']['position_mm'],D_minus_R_K=row['D_minus_R_K']['position_mm'],
            per_segment=row['D_minus_R_A']['per_segment'],arm_squared_error_fraction=float(squared[:,arm_ids][valid[:,arm_ids]].sum()/total),
            non_arm_position_mm=distribution(np.sqrt(squared[:,other][valid[:,other]])*1000),sides={})
        # All downstream upper-limb position error is translated from the upper
        # arm anchor: compare full vectors, not differences of percentiles.
        for side in ('L','R'):
            ids=[CANONICAL_BODIES.index(side+n) for n in ('UpperArm','Forearm','Hand')]
            good=valid[:,ids].all(1)
            r['sides'][side]=dict(anchor_translation_mm=distribution(np.linalg.norm(delta[good,ids[0]],axis=-1)*1000),
                downstream_minus_anchor_error_mm=distribution(np.linalg.norm(delta[good][:,ids[1:]]-delta[good,ids[0],None],axis=-1)*1000))
            if row['method']=='primal':
                names=meta['rig']['names'];parents=meta['rig']['parents'];rest=np.asarray(meta['rig']['neutral_joints']);P=meta['native_positions']
                j=public_names(names).index(SEGMENTS[side+'UpperArm']);p=parents[j]
                length=np.linalg.norm(rest[j]-rest[p]);distance=np.linalg.norm(z['A_frames'][:,ids[0],:3,3]-P[:,p],axis=-1)
                observed_error=np.linalg.norm(delta[:,ids[0]],axis=-1)
                r['sides'][side].update(auxiliary_parent=names[p],source_girdle_alias_recognized=False,
                    declared_last_edge_m=float(length),needed_last_edge_m=distribution(distance[good]),
                    equation_error_m=float(abs(observed_error[good]-abs(distance[good]-length)).max(initial=0)))
        result.append(r)
    native=[read(r) for r in gate['native_audits']];rot=[r for r in native if isinstance(r['native_fk'],dict)]
    summary=dict(routes=len(result),gate_passed=False,fitting_started=False,records=result,
        native_rotation_routes=len(rot),position_routes=len(native)-len(rot),
        native_FK_max_m=max(r['declared_position_max_m'] for r in rot),formula_max_deg=max(r['world_formula_max_error_deg'] for r in rot),
        observed_failure='Six upper-limb origins displaced; missing Han shoulder-girdle aliases in unchanged S7-v2 scaffold. Remaining nine segment positions retained.',
        causal_limit='The measured distal-edge length equation accounts for the PRIMAL shoulder-anchor errors. No counterfactual export or solver run was performed.',
        next_change_requires_review='Add explicit Han LShoulderGirdle/RShoulderGirdle semantics and validate full 17-to-baseline topology in a separately versioned exporter; do not edit the frozen S7-v2 bytes.')
    write_new(OUT/'conversion_diagnosis.json',summary)
    print('routes',len(result),'arm SSE share min',min(r['arm_squared_error_fraction'] for r in result),'nonarm max mm',max(r['non_arm_position_mm']['max'] for r in result))

if __name__=='__main__':main()
