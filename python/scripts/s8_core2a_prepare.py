"""Freeze all input identities and source-only pilots before prediction scores."""
from motiogen.evalkit.alignment.s8_core2a_access import *
from motiogen.evalkit.alignment.s8_core2a_source import nonflat
import numpy as np


def main():
    install_guard(); records=[]; refs=[];models=[];old=read(X3/'registration.json')
    for actor in ACTORS:
        sid=require_actor(actor)
        for ref in read(X3/('han__'+sid)/'source_audit/index.json')['records']:
            row=read(ref);assert row['actor_id']==actor
            refs.extend([ref,row['source'],row['arrays']])
            if row.get('states'):refs.append(row['states'])
            records.append({k:row[k] for k in ('actor_id','motion_id','action','family','source','arrays','states','frames','k_disposition','eligible_optical_frames','hard_conflict_frames')}|
                dict(source_receipt=ref,nonflat=nonflat(row['action']),original_group=row['motion_id'].removesuffix('_full')))
        model=next(r for r in read(ROOT/'config/evalkit_osim_alignment_v1/s8_core1_mx_registry_v1.json')['actors'] if r['actor_id']==actor)
        models.append(model);refs.extend([model['parent'],model['model'],model['receipt']])
    assert len(records)==253
    jobs=[]
    for group in read(FK_ROOT/'fit_execution_plan.json')['groups']:
        require_actor(group['actor_id'])
        if group['arm']!='C':continue
        for ref in group['jobs']:
            job=read(ref);require_actor(job['actor_id']);r=read(Path(job['output'])/'result.json')
            refs.extend([ref,asset(Path(job['output'])/'result.json'),r['trajectory']])
            jobs.append(dict(actor_id=job['actor_id'],method=job['method'],window_id=job['window_id'],route=job['route'],trajectory=r['trajectory']))
    assert len(jobs)==128
    pilots=[]
    for family in ('static','jump'):
        pilots.append(next(r for r in sorted(records,key=lambda r:(r['actor_id'],r['motion_id']))
            if r['family']==family and not r['nonflat'] and r['eligible_optical_frames']>54))
    protocol=asset(ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_protocol_v1.json');refs.append(protocol)
    for actor in ACTORS:
        refs.append(asset(X3/actor.replace('/','__')/'source_audit/optical_template.json'))
    refs += [asset(FK_ROOT/'stress_panel.json'),asset(X3/'20261129_s8_core1_han_force_audit_and_closure.summary.json'),
             asset(Path('/home/heinrich/MorionGen/config/evalkit_x_20261122/protocol.json')),
             asset(ROOT/'config/evalkit_v11_20261107.json')]
    write(OUT/'registration.json',dict(schema='s8-core2a-inputs-v1',protocol=protocol,records=records,models=models,jobs=jobs,
        propagation_panel=asset(FK_ROOT/'stress_panel.json'),pilots=[r['motion_id'] for r in pilots],
        inputs=list({r['path']:r for r in refs}.values()),external_lock=True,**FLAGS))
    import scipy,sys,os
    write(OUT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}))
    print('Frozen source rows',len(records),'Arm C routes',len(jobs),'pilots',[r['motion_id'] for r in pilots],flush=True)


if __name__=='__main__':main()
