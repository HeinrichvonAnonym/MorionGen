"""Check all final native arrays and preserve exact regression identities."""
import json
import xml.etree.ElementTree as ET
import numpy as np
from collections import Counter
from x_tipping_access import *
from x_tipping_injection import CASES

def regressions():
    records={};attempts=[]
    for p in [OUT/'joint_regression'/n for n in ('pytest_results.xml','pytest_results_dependency.xml','pytest_results_repair.xml')]+[OUT/'tests/tipping_current.xml',OUT/'tests/tipping_final.xml',OUT/'tests/tipping_statistics.xml',OUT/'tests/tipping_mode.xml',OUT/'tests/tipping_mode_repair.xml',OUT/'restored_regression/pytest_results.xml',OUT/'tests/tipping_html_review.xml',OUT/'tests/tipping_delivery.xml']:
        verify(asset(p));counts=Counter()
        for c in ET.parse(p).iter('testcase'):
            module=next(x for x in c.get('classname').split('.') if x.startswith('test_'));key=module+'::'+c.get('name')
            fail=c.find('failure');error=c.find('error');skip=c.find('skipped')
            status='failed' if fail is not None or error is not None else 'skipped' if skip is not None else 'passed'
            records[key]=dict(identity=key,status=status,reason=skip.get('message') if skip is not None else None);counts[status]+=1
        attempts.append(dict(source=asset(p),counts=dict(counts)))
    counts=dict(Counter(r['status'] for r in records.values()))
    result=dict(unique=len(records),counts=counts,attempts=attempts,skips=[r for r in records.values() if r['status']=='skipped'],failures=[r for r in records.values() if r['status']=='failed'],new_tests=sum(k.startswith('test_x_tipping_dev::') for k in records))
    write(OUT/'tests/regression_acceptance_delivery.json',result);return result

def main():
    reg=read(OUT/'registration.json');checks=[];issues=[];details=[]
    for route in reg['routes']:
        require_actor(route['actor_id']);dest=OUT/'final_runs'/route['window_id']/route['label'];m=next(m for m in reg['models'] if m['actor_id']==route['actor_id']);verify(m['model'])
        root=ET.parse(m['model']['path']).getroot();coords={c.get('name'):c for c in root.findall('.//Coordinate')};names=m['names']
        if not (dest/'complete.json').exists():issues.append(dict(route=route['window_id']+'/'+route['label'],reason='incomplete_route'));continue
        control=arrays(route['actor_id'],read(dest/'control.json')['arrays'])
        source=arrays(route['actor_id'],route['q']);selection=(source['time']>=route['bounds_s'][0]-1e-8)&(source['time']<=route['bounds_s'][1]+1e-8)
        observed=source['observed'][selection];continuity=observed[1:]&observed[:-1]&~source['source_break'][selection][1:]
        angular=[i for i,n in enumerate(names) if n not in ('pelvis_tx','pelvis_ty','pelvis_tz')]
        for case,kind,amplitude in CASES:
            rec=read(dest/(case+'.json'));z=arrays(route['actor_id'],rec['arrays']);bad=0;locked=0;excess=0.
            nonfinite=int(np.sum(~np.isfinite(z['q'])))
            for i,n in enumerate(names):
                lo,hi=np.fromstring(coords[n].findtext('range'),sep=' ');bad+=int(np.sum((z['q'][:,i]<lo-1e-10)|(z['q'][:,i]>hi+1e-10)))
                excess=max(excess,float(np.max(np.maximum(lo-z['q'][:,i],z['q'][:,i]-hi),initial=0.)))
                if coords[n].findtext('locked')=='true':locked+=int(np.sum(z['q'][:,i]!=float(coords[n].findtext('default_value'))))
            same_q=bool(np.array_equal(z['q'],control['q'])) if kind=='compression' else None
            legs_zero=bool(np.array_equal(z['q'][:,:22],control['q'][:,:22])) if kind.startswith('lumbar') else None
            same_grid=len(z['time'])==len(control['time']) and np.array_equal(z['time'],control['time'])
            if same_grid:
                delta=z['polygons']-control['polygons'];v=np.isfinite(delta).all((1,2,3));up=float(np.max(delta[v,:,:,1],initial=0));down=float(np.max(-delta[v,:,:,1],initial=0));slide=float(np.max(np.linalg.norm(delta[v][...,[0,2]],axis=-1),initial=0))
            elif same_q:up=down=slide=0.
            else:up=down=slide=None
            offset=z['q'][:,angular]-control['q'][:,angular]
            offset_steps=np.max(abs(np.diff(offset,axis=0)),axis=1)[continuity]*180/np.pi
            item=dict(actor=route['actor_id'],window=route['window_id'],label=route['label'],case=case,native_frames=len(z['q']),domain_violations=bad,locked_violations=locked,compression_q_identical=same_q,lumbar_legs_identical=legs_zero,suspension_increment_max_m=up,penetration_increment_max_m=down,slip_displacement_increment_max_m=slide,foot_drift_max_m=rec['foot_drift_max_m'],fk_max_m=rec['native_fk_max_m'],target_reached=rec['geometry']['target_reached'],actual_tilt_min=rec['geometry'].get('actual_deg_min',rec['geometry']['actual_deg']),actual_tilt_max=rec['geometry'].get('actual_deg_max',rec['geometry']['actual_deg']))
            details.append(item)
            native_finite=np.isfinite(z['native_required']).all(1)
            item.update(native_fk_frames=int(native_finite.sum()),foot_comparison_frames=int(np.sum(native_finite&np.isfinite(control['native_required']).all(1))),nonfinite_coordinates=nonfinite,domain_excess_max=excess)
            item['angular_injection_step_max_deg']=float(np.max(offset_steps,initial=0))
            item['angular_injection_step_p95_deg']=float(np.percentile(offset_steps,95)) if len(offset_steps) else None
            if bad or locked or nonfinite or same_q is False or legs_zero is False or rec['foot_drift_max_m']>=.001 or rec['native_fk_max_m']>=1e-12 or any(not r['numerical_zero_at_1e_9'] for r in rec['constraints'].values()):issues.append(item)
    for actor in ACTORS:
        rows=[r for r in details if r['actor']==actor]
        checks.append(dict(actor=actor,cases=len(rows),native_frames=sum(r['native_frames'] for r in rows),domain_violations=sum(r['domain_violations'] for r in rows),locked_violations=sum(r['locked_violations'] for r in rows),foot_drift_max_m=max(r['foot_drift_max_m'] for r in rows),fk_max_m=max(r['fk_max_m'] for r in rows),suspension_increment_max_m=max(r['suspension_increment_max_m'] or 0 for r in rows),penetration_increment_max_m=max(r['penetration_increment_max_m'] or 0 for r in rows),slip_increment_max_m=max(r['slip_displacement_increment_max_m'] or 0 for r in rows),A_target_reached=sum(r['target_reached'] for r in rows if r['case'].startswith('ankle')),A_planned=sum(r['case'].startswith('ankle') for r in rows)))
        checks[-1]['A_angular_injection_step_max_deg']=max((r['angular_injection_step_max_deg'] for r in rows if r['case'].startswith('ankle')),default=0.)
        checks[-1].update(native_fk_frames=sum(r['native_fk_frames'] for r in rows),foot_comparison_frames=sum(r['foot_comparison_frames'] for r in rows),nonfinite_coordinates=sum(r['nonfinite_coordinates'] for r in rows),domain_excess_max=max(r['domain_excess_max'] for r in rows))
    write(OUT/'native_acceptance_details.json',details)
    write(OUT/'native_acceptance.json',dict(actors=checks,issues=issues,planned_cases=1512,completed_cases=len(details),native_XML_bytes_unchanged=True,numerical_geometry_zero_tolerance_m=1e-9,domain_roundoff_tolerance=1e-10,geometry_note='Displacement per matched spatial frame, not velocity-based skating. Native time-compression q must be byte-identical. Raw sub-nanometre equality error retained. Native FK denominator counts finite native-demand frames; foot comparisons additionally require a finite matched control frame.'))
    tests=regressions();print('native issues',len(issues),'regression',tests['counts'],flush=True)
    if issues or tests['failures']:raise SystemExit(1)

if __name__=='__main__':main()
