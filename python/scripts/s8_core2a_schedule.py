"""Timing-only deterministic scope; neither errors nor successes select rows."""
from motiogen.evalkit.alignment.s8_core2a_access import *


if __name__=='__main__':
    install_guard();r=read(OUT/'registration.json');native=[];prediction=[]
    for name in r['pilots']:
        native.append(read(OUT/'han__s001/native'/name/'result.json'))
        prediction.append(read(OUT/'han__s001/prediction'/name/'result.json'))
    nc=max(v['elapsed_seconds']/v['source_frames'] for v in native)
    pc=max(v['elapsed_seconds']/v['evaluation_frames'] for v in prediction)
    rows=[x for x in r['records'] if x['states'] and not x['nonflat'] and x['eligible_optical_frames']]
    candidates=sorted(rows,key=lambda x:(x['actor_id'],x['motion_id']))
    # Reserve for 128 native Arm C routes plus all clean/6-defect native-clock
    # predictions and 16 reference windows. Uses the slower 14-method pilot.
    propagation_reserve=1.25*(16000*nc+7*(16000+19000)*(pc/14)+60)
    def estimate(selected):return 1.25*(sum(x['frames'] for x in r['records'] if x['states'])*nc+
        sum(x['eligible_optical_frames'] for x in selected)*pc+20)/2+propagation_reserve/2
    full=estimate(candidates);mode='full';chosen=candidates
    if full>7200:
        mode='deterministic_panel';names=set()
        for actor in ACTORS:
            for family in ('static','walk','squat','jump','other'):
                eligible=[x for x in candidates if x['actor_id']==actor and x['family']==family]
                if eligible:names.add(eligible[0]['motion_id'])
        names.update(x['motion_id'] for x in candidates if x['family']=='walk')
        panel=read(r['propagation_panel']);names.update(w['motion_id'] for w in panel['windows'])
        chosen=[x for x in candidates if x['motion_id'] in names]
    missing=[dict(actor_id=a,family=f) for a in ACTORS for f in ('static','walk','squat','jump','other')
        if not any(x['actor_id']==a and x['family']==f for x in chosen)]
    result=dict(mode=mode,native_records=len(r['records']),source_eligible_records=len(candidates),
        source_eligible_frames=sum(x['eligible_optical_frames'] for x in candidates),
        prediction_records=len(chosen),prediction_frames_estimate=sum(x['eligible_optical_frames'] for x in chosen),
        prediction_motions=[x['motion_id'] for x in chosen],not_selected_motions=[x['motion_id'] for x in candidates if x not in chosen],
        all_walk_records=sum(x['family']=='walk' for x in chosen),missing_actor_family_cells=missing,
        native_seconds_per_frame=nc,prediction_seconds_per_frame_all_configurations=pc,
        conservative_full_seconds=full,conservative_selected_seconds=estimate(chosen),
        propagation_reserve_seconds=propagation_reserve,workers=2,margin=1.25,
        pilot_receipts=[asset(OUT/'han__s001'/part/name/'result.json') for part in ('native','prediction') for name in r['pilots']],
        selected_without_score_access=True,**FLAGS)
    write(OUT/'execution_plan.json',result)
    print('Timing plan',mode,len(chosen),'records',result['all_walk_records'],'walk; full minutes',round(full/60,1),'selected minutes',round(estimate(chosen)/60,1),flush=True)
