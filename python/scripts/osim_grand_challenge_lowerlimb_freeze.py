#!/usr/bin/env python
"""Freeze source dispositions and preregistration; no actor calibration/IK."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import argparse,hashlib,io,json,zipfile
import numpy as np
import osim_grand_challenge_lowerlimb_prep as p
u=p.u;ll=p.ll;a=p.a;pre=p.pre;OUT=p.OUT;PREV=p.PREV


def corroborate():
    reg,_,_=p.inputs();records=u.read(OUT/'source_core_records.json')['rows']
    wanted={(r['competition'],r['trial']) for r in reg['rows'] if r['status']!='decoded' and r['competition'] in ('3','4')}
    wanted|={(r['competition'],r['trial']) for r in records if r['world_basis'] is None and r['competition'] in ('3','4','5')}
    # Native C3D checks only, distinct from original optical-member denominator.
    index=u.read(reg['prepared_index']);sources=[]
    for inv in index['archive_inventories']:
        c=Path(inv['archive']['path']).name[0]
        hits=[e for e in inv['entries'] if Path(e['member']).suffix.lower()=='.c3d' and (c,Path(e['member']).stem.lower()) in wanted]
        if not hits:continue
        z=zipfile.ZipFile(inv['archive']['path'])
        for chain in inv['nested_chain']:
            b=z.read(chain['member']);assert hashlib.sha256(b).hexdigest()==chain['sha256'];z=zipfile.ZipFile(io.BytesIO(b))
        for e in hits:
            b=z.read(e['member']);trial=Path(e['member']).stem.lower();dest=OUT/'native_c3d'/c/Path(e['member']).name;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert dest.read_bytes()==b
            else:
                with dest.open('xb') as f:f.write(b)
            d=p.IntelFloatPoints(b);ns=[ll.normalized(n) for n in d.names];x=d.points.copy();x[~d.valid]=np.nan
            matches=[]
            for row in reg['rows']:
                if (row['competition'],row['trial'],row['preprocessing'],row['format'])!=(c,trial,'raw','trc'):continue
                struct,literal=ll.trc_structure(row['source']['path'])
                if len(literal)!=d.frames:continue
                labels=struct['normalized_labels'];complete=[i for i,v in enumerate(literal) if v is not None and len(v)==len(labels)]
                errors={}
                for basis in ('Y_up','Z_up'):
                    diffs=[]
                    for n in labels:
                        if n not in ns:continue
                        j=ns.index(n);k=labels.index(n);idx=[i for i in complete if d.valid[i,j]]
                        if not idx:continue
                        v=np.array([literal[i][k] for i in idx])*.001
                        # Native C3D floor/axis convention is +Z; compare in common +Y view.
                        pred=ll.to_y_up(v,basis);truth=ll.to_y_up(d.points[idx,j],'Z_up');diffs.extend(np.linalg.norm(pred-truth,axis=1))
                    errors[basis]=a.distribution(diffs)
                best=min(errors,key=lambda k:errors[k]['rms_m'] if errors[k]['rms_m'] is not None else float('inf'))
                matches.append(dict(raw_source=row['source'],complete_raw_rows=len(complete),comparison=errors,selected_basis=best,
                    source_geometry_equal=errors[best]['max_m'] is not None and errors[best]['max_m']<1e-6))
            fp=d.parameters.get('FORCE_PLATFORM:CORNERS');floor=None
            if fp is not None and fp.kind==4 and len(fp.payload):
                values=np.frombuffer(fp.payload,dtype='<f4').reshape(fp.dimensions,order='F')
                floor=dict(parameter='FORCE_PLATFORM:CORNERS',shape=fp.dimensions,minimum=np.min(values,axis=tuple(range(1,values.ndim))),maximum=np.max(values,axis=tuple(range(1,values.ndim))))
            sources.append(dict(competition=c,trial=trial,source=u.asset(dest),archive=inv['archive'],nested_chain=inv['nested_chain'],member=e['member'],
                names=ns,frames=d.frames,first_time_s=float(d.times[0]),last_time_s=float(d.times[-1]),raw_TRC_comparison=matches,
                basis_witness=ll.global_basis(x,ns),force_platform_corners=floor,rigid_bounds=p.bounds(x,ns,c),
                native_validity_used=True,source_coordinate_repair=False))
    p.write(OUT/'native_c3d_index.json',dict(sources=sources,does_not_expand_1159_original_members=True,**p.DENIALS))
    print(json.dumps(dict(native_sources=len(sources),world_crosschecks=[(r['competition'],r['trial'],r['raw_TRC_comparison']) for r in sources])),flush=True)


def clock_audit():
    from osim_grand_challenge_pairing_audit import clock_metadata,clock_compare
    records=u.read(OUT/'effective_capture_ledger.json')['rows'];pair=u.read(PREV/'pairing_v2/trial_pairing.json')['rows'];results=[]
    for r in records:
        if not r.get('native_C3D'):continue
        d=p.IntelFloatPoints(Path(r['source']['path']).read_bytes());pr=next(v for v in pair if (v['competition'],v['trial'])==(r['competition'],r['trial']))
        streams={s['source']['sha256']:s for s in pr['streams'] if s['kind']=='measured_implant_load' and s['preprocessing']=='synchronized' and s['match_basis'] in ('exact_normalized_source_trial_name','same_subject_action_index_separator_alias')}
        checks=[]
        for s in streams.values():
            assert u.sha(s['source']['path'])==s['source']['sha256']
            meta,t=clock_metadata(Path(s['source']['path']).read_bytes(),strict=True)
            checks.append(dict(stream=s['source'],metadata=meta,comparison=None if t is None else clock_compare(d.times,t)))
        results.append(dict(competition=r['competition'],trial=r['trial'],native_source=r['source'],checks=checks,clock_adjustment_applied=False,
            original_native_vs_publisher_offset=r['native_minus_previously_selected_clock_s'],production_status=r['production_status']))
    p.write(OUT/'native_knee_clock_overlap.json',dict(rows=results,positive_overlap=sum(any(s['comparison'] and s['comparison']['overlap_s']>0 for s in r['checks']) for r in results),
        latency_accuracy_proven=False,**p.DENIALS))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['corroborate','clock_audit']);args=parser.parse_args()
    u.environment();u.dependencies(__file__)
    if args.mode=='corroborate':corroborate()
    elif args.mode=='clock_audit':clock_audit()
