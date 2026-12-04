"""Runtime transitive isolation, final paired completeness and frozen entry ABI."""
import json
from pathlib import Path
import subprocess
import sys
from motiogen.evalkit.alignment.core._io import asset,read
ROOT=Path(__file__).resolve().parents[2]


def test_fresh_runtime_imports_no_frozen_pipelines_or_reference_exporters(tmp_path):
    code='''import json,sys
from motiogen.evalkit.alignment import k2_entry
print(json.dumps(sorted(sys.modules)))
'''
    modules=json.loads(subprocess.check_output([sys.executable,'-B','-c',code],cwd=tmp_path,text=True))
    catalog=read(asset(ROOT/'config/evalkit_osim_alignment_v1/active_architecture_v1.json'))
    frozen={'motiogen.evalkit.alignment.'+Path(e['path']).stem for e in catalog['entries'] if e['class']=='frozen_historical' and e['path'].endswith('.py')}
    assert not frozen.intersection(modules)
    assert not {'motiogen.evalkit.k.fitting','motiogen.evalkit.k.k4_fitting','motiogen.evalkit.alignment.s7_degradation'}.intersection(modules)


def test_final_panel_all_arms_retained_and_no_legacy_algorithm_diff():
    cfg=read(asset(ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v1.json'));out=Path(cfg['output_root'])
    gate=read(asset(out/'stage2_gate_reviewed.json'));assert gate['accepted']
    rows=read(asset(out/'authoritative_routes.json'))['records'];counts={a:0 for a in ('A','B','C')}
    for ref in rows:counts[read(ref)['arm']]+=1
    assert counts=={'A':144,'B':256,'C':256}
    paths=['utils/motiogen/evalkit/k/fitting.py','utils/motiogen/evalkit/k/k4_fitting.py',
        'python/scripts/evalkit_k4_run.py','python/scripts/evalkit_k.py','config/evalkit_osim_alignment_v1/dashboard_closure_v1.json']
    assert subprocess.check_output(['git','diff','a0a8aba9','--',*paths],cwd=ROOT)==b''


def test_historical_degrees_match_independent_archived_native_joint_positions():
    import importlib.util
    import numpy as np
    from motiogen.evalkit.alignment.core.target_kinematics import NativeTarget
    from motiogen.evalkit.alignment.s7_formats import arrays
    spec=importlib.util.spec_from_file_location('s7_k4_readout_test',ROOT/'python/scripts/s7_evaluate_k4.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    panel=read(asset(ROOT/'config/evalkit_osim_alignment_v1/s7_development_panel_v1.json'))
    old=next(w for w in panel['windows'] if w['k4_window_key'])['k4_routes']['ardy'];fit=arrays(old['fit'])
    native=NativeTarget(old['model'],fit['labels'].tolist());q=module.native_coordinates(native,fit['coords'])
    frames=native.evaluate(q,['talus_l']);frame=native.model.getJointSet().get('ankle_l').getChildFrame()
    p=frame.findTransformInBaseFrame().p();offset=np.array([p.get(i) for i in range(3)])
    actual=frames[:,0,:3,3]+frames[:,0,:3,:3]@offset
    expected=fit['body_positions'][:,fit['body_names'].tolist().index('left_ankle')]
    np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)
    wrong=native.evaluate(fit['coords'],['talus_l'])[:,0,:3,3]
    assert np.max(abs(wrong-expected))>.01
    assert np.array_equal(q[:,fit['labels'].tolist().index('pelvis_ty')],fit['coords'][:,fit['labels'].tolist().index('pelvis_ty')])


def test_evaluation_resampling_never_claims_interpolation_or_unresolved_as_convergence():
    import numpy as np
    from motiogen.evalkit.alignment.core.s7_metrics import interpolate_trajectory
    ledger=dict(time=np.array([0.,.05,.1]),q=np.array([[0.],[1.],[2.]]),observed=np.ones(3,bool),
        source_segment_id=np.zeros(3,int),solver_status=np.array([1,0,1]),coordinate_names=np.array(['q']))
    r=interpolate_trajectory(ledger,np.array([0.,.025,.05,.075,.1]))
    np.testing.assert_array_equal(r['solver_status'],[1,2,0,2,1])
    np.testing.assert_array_equal(r['endpoint_solver_status'][1],[1,0])
    assert r['interpolated'].sum()==2
