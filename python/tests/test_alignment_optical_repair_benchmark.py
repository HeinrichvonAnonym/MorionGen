import numpy as np
from motiogen.evalkit.alignment.artifacts import asset,write_new
from motiogen.evalkit.alignment.optical_quality import calibrate_detector
from motiogen.evalkit.alignment.optical_repair_benchmark import record_benchmark,test_starts as eligible_starts


def test_artificial_occlusion_and_jumps_are_scored_against_original_values(tmp_path):
    t=np.arange(300)/120.;names=['a','b','c','d'];local=np.array([[0,0,0],[.1,0,0],[0,.15,0],[.1,.15,.02]])
    p=local[None]+np.column_stack([t*.04,t*0,t*.01])[:,None]
    detector=calibrate_detector([{'id':'cal1','points':p[:140],'times':t[:140]},
                                {'id':'cal2','points':p[140:],'times':t[140:]}],names,{'body':names})
    raw=tmp_path/'raw.npz';np.savez(raw,points=p,times=t,names=names)
    quality=tmp_path/'quality.npz';np.savez(quality,reasons=np.zeros((300,4),np.uint8))
    record={'decoded':asset(raw),'quality':asset(quality),'detector':write_new(tmp_path/'detector.json',detector),
            'member':'validation.csv','actor_id':'test/one','role':'development_validation'}
    cfg={'hidden_frames':[1,4,10],'maximum_spans_per_marker_and_gap':3,'jump_hidden_frames':[1,4],
         'maximum_jump_spans_per_marker_and_gap':2,'injected_translation_m':[.04,.05,.03]}
    result=record_benchmark(record,cfg,{'body':names[:3]})
    assert all(r['error_m']['quantiles'][-1]<1e-14 for r in result['position_occlusion'])
    assert all(r['rotation_error_deg']['quantiles'][-1]<1e-10 for r in result['frame_occlusion'])
    assert sum(r['detected_samples'] for r in result['jump_injection'])==sum(r['injected_samples'] for r in result['jump_injection'])
    assert not any(r['additional_noninjected_masked_samples'] for r in result['jump_injection'])
    assert not result['A_qualified'] and not result['parameters_tuned_from_probe_results']
    scoped=record_benchmark(record,{**cfg,'marker_names':['d'],'body_names':[]},{'body':names[:3]})
    assert scoped['tested_markers']==['d'] and scoped['tested_frame_bodies']==[]
    assert scoped['position_occlusion']==[r for r in result['position_occlusion'] if r['marker']=='d']
    assert not scoped['frame_occlusion']


def test_ineligible_gap_duration_is_not_a_hidden_test_case():
    t=np.arange(100)*.02;valid=np.ones(100,bool)
    assert not len(eligible_starts(valid,t,10,3))
