"""Independent final accounting: clocks, masks, causal history and full roster."""
from pathlib import Path
import numpy as np
from .artifacts import asset,verify_asset,write_new
from .optical_pipeline import read
from .fixed_skeleton_features import DENIALS


def timestamp_difference_roundoff(left,right):
    """Half an ulp per stored endpoint, plus subtraction arithmetic only.

    Absolute epoch clocks cannot be audited with a relative-clock 1e-12 s
    tolerance. This is a derived IEEE-754 bound, not an enlarged gap policy.
    """
    return .5*(abs(np.spacing(float(left)))+abs(np.spacing(float(right))))+2*np.finfo(float).eps*max(.1,abs(right-left))


def run(index_path,statistics,output):
    output.mkdir(parents=True,exist_ok=False);idx=read(asset(index_path));reg=read(idx['registration']);cfg=reg['config'];names=list(cfg['markers'])
    total=0;points=0;old_points=0;count=0;rows=[];max_age=0.;max_gap=0.;repair_max=0.;boundary_spans=0;clock_bound_max=0.
    for a in idx['actors']:
        actor=read(a['result']);prep=read(actor['prepared']);cal=read(prep['calibration']);verify_asset(cal['model'])
        source_actor=read(prep['source'])
        expected={(r['member'],r['role']) for r in source_actor['records']}
        actual={(r['member'],r['role']) for r in actor['records']}
        if expected!=actual or len(actual)!=15:raise ValueError('Original roster or roles changed')
        model_ids=set();actor_frames=0
        for rr in actor['records']:
            r=read(rr['result']);mr=read(r['source_mask']);src=read(r['source'])
            for ref in (r['states'],mr['mask'],src['decoded'],src['quality']):verify_asset(ref)
            with np.load(src['decoded']['path']) as z:clock=z['times'];raw_names=z['names'].tolist()
            with np.load(src['quality']['path']) as z:old=z['reasons']
            with np.load(mr['mask']['path']) as z:
                new=z['reasons'];repaired=z['imputed'];protected=z['long_protected']
                assert np.array_equal(clock,z['times']) and raw_names==z['names'].tolist()
                assert not (repaired&protected).any()
            order=[raw_names.index(n) for n in names]
            with np.load(r['states']['path']) as z:
                t=z['time'];e=z['marker_residual_m'];eo=z['old_mask_marker_residual_m'];s=z['solver_status']
                analytic=z['initial_analytic_source'];history=z['initial_history_source']
            assert np.array_equal(t,clock) and e.shape==(len(clock),42)
            assert np.array_equal(np.isfinite(e),new[:,order]==0)
            assert np.array_equal(np.isfinite(eo),old[:,order]==0)
            assert r['frames']==len(t) and r['converged_frames']==int((s>0).sum())
            assert r['model']==cal['model'] and r['calibration']==prep['calibration']
            assert r['repaired_samples_used']==0 and r['A_qualified'] is False and r['k2_0_allowed'] is False
            for indices in (analytic,history[:,None]):
                valid=indices>=0;frame=np.broadcast_to(np.arange(len(t))[:,None],indices.shape)
                assert (indices[valid]<=frame[valid]).all()
                ages=(t[frame[valid]]-t[indices[valid]])
                if len(ages):max_age=max(max_age,float(ages.max()))
                assert (ages<=.1+1e-12).all()
            for span in mr['repair_spans']:
                left,right=span['endpoints'];bound=timestamp_difference_roundoff(t[left],t[right])
                assert span['duration_s']==float(t[right]-t[left])
                repair_max=max(repair_max,span['duration_s']);clock_bound_max=max(clock_bound_max,bound)
                boundary_spans+=int(span['duration_s']>.1)
                assert span['duration_s']<=.1+bound
            max_gap=max(max_gap,r['native_FK_max_m']);assert r['native_FK_max_m']<=1e-10 and r['native_matrix_max']<=1e-10
            model_ids.add(r['model']['sha256']);total+=len(t);actor_frames+=len(t);count+=1
            points+=int(np.isfinite(e).sum());old_points+=int(np.isfinite(eo).sum())
        assert len(model_ids)==1
        rows.append({'actor':a['actor_id'],'motions':15,'frames':actor_frames,'unique_model_hashes':list(model_ids),'source_roles_unchanged':True})
    assert len(rows)==13 and count==195 and total==2621445
    stats=read(asset(statistics/'index.json'));full=read(stats['full_roster'])
    assert full['fit_errors_m']['n']==points and full['old_mask_audit_errors_m']['n']==old_points
    audit=write_new(output/'audit.json',{'actors':rows,'motions':count,'frames':total,'retained_original_points':points,
        'old_mask_original_points':old_points,'maximum_causal_age_s':max_age,'maximum_repair_span_s':repair_max,
        'repair_cap_s':.1,'epoch_clock_roundoff_bound_max_s':clock_bound_max,
        'stored_boundary_spans_with_positive_float_roundoff':boundary_spans,
        'repair_bound_basis':'half an IEEE-754 ulp per absolute clock endpoint plus subtraction arithmetic; no source mask or gap policy change',
        'maximum_native_FK_gap_m':max_gap,'all_checks_passed':True,'source':asset(index_path),
        'engineering_acceptance_evaluated':False,'A_qualified':False,**DENIALS})
    # Distinguish all-frame denominators from the observed-frame conditional
    # solver rate in the detailed regional table. No statistical value changes.
    original=statistics/'table.md';text=original.read_text();before,sep,regional=text.partition('## 逐演员、逐部位')
    assert sep
    regional=regional.replace('| 总帧数 | 全身数值收敛率 |','| 有原始观测的帧数 | 这些帧的全身 IK 收敛率 |')
    published=output/'table.md';published.write_text(before+sep+regional)
    return write_new(output/'index.json',{'accounting_audit':audit,'full_table':asset(published),
        'statistics':asset(statistics/'index.json'),'table_header_clarification_only':True,
        'A_qualified':False,**DENIALS})
