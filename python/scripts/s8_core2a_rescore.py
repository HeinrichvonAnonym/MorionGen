"""Uniform final metric implementation; immutable pilot predictions stay intact."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_access import *
from motiogen.evalkit.alignment.core.s8_core2a_metrics import score
from motiogen.evalkit.alignment.core.s8_core2a_predict import GRID
from s8_core2a_predict import key


if __name__=='__main__':
    install_guard();reg=read(OUT/'registration.json');plan=read(OUT/'execution_plan.json');refs=[]
    for row in reg['records']:
        if row['motion_id'] not in plan['prediction_motions']:continue
        base=OUT/row['actor_id'].replace('/','__');r=read(base/'prediction'/row['motion_id']/'result.json')
        n=read(base/'native'/row['motion_id']/'result.json');verify(n['arrays']);verify(r['arrays'])
        with np.load(n['arrays']['path'],allow_pickle=False) as a:z={k:a[k] for k in ('time','eligible','gold_raw','gold_lp10','gold_tristate')}
        with np.load(r['arrays']['path'],allow_pickle=False) as a:
            mass,height=ANTHRO[row['actor_id']];scores={};count=(z['gold_tristate']==2).sum(1)
            for f,w in [('physics',0.),*GRID]:
                name=key(f,w);scores[name]={}
                for bw in ('raw','lp10'):
                    scores[name][bw]={kind:score(a[name+'_'+bw],z['gold_'+bw],z['time'],z['eligible'],mass,height,r['events'],mask)
                        for kind,mask in [('all',None),('single',count==1),('double',count==2)]}
        result={**r,'scores':scores,'initial_prediction_receipt':asset(base/'prediction'/row['motion_id']/'result.json'),
            'final_metric_implementation':asset(ROOT/'utils/motiogen/evalkit/alignment/core/s8_core2a_metrics.py')}
        refs.append(write(base/'scores'/f"{row['motion_id']}.json",result))
    write(OUT/'scoring_registry.json',dict(records=refs,missing_core_metric_policy='infinite selection error represented as null; censored-event missingness is source coverage and not a fabricated metric'))
    print('Uniform final scores',len(refs),flush=True)
