"""Independent translation-projection/native-model and geometry-prior checks."""
from pathlib import Path
import ast,copy,inspect,json,textwrap
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit import han_pelvis_diagnostics as d
from motiogen.evalkit.alignment.core import optical_prescreen as pre


def fixture():
    sk=d.compiler.FixedSkeleton(('Pelvis','Thorax','LThigh','RThigh'),(-1,0,0,0),
        np.array([[0,0,0],[0,.4,0],[-.1,-.1,0],[.1,-.1,0]]),('ZXY',)*4)
    sites=np.tile([[.1,0,0],[0,.1,0],[0,0,.1],[.04,-.03,.02]],(4,1));owners=np.repeat(np.arange(4),4)
    rng=np.random.default_rng(42);q=Rotation.from_rotvec(rng.normal(0,.2,(20,3))).as_matrix().reshape(5,4,3,3)
    root=rng.normal(0,.1,(5,3));p=d.ReviewedFixedTreeIK(sk,owners,sites).evaluate(q,root)
    return sk,owners,sites,q,root,p


def test_projected_jacobian_matches_finite_differences_with_missing_points():
    sk,owners,sites,q,root,p=fixture();p[:,owners==1]+=[.02,.08,-.03];p[0,4]=np.nan
    ik=d.ProjectedThoraxIK(sk,owners,sites);pred,J=ik.projected(q,root,p,True);eps=1e-6
    for k in range(3*len(sk.names)+3):
        qp=q.copy();qm=q.copy();rp=root.copy();rm=root.copy()
        if k<3*len(sk.names):
            v=np.zeros(3);v[k%3]=eps;j=k//3
            qp[:,j]=q[:,j]@Rotation.from_rotvec(v).as_matrix();qm[:,j]=q[:,j]@Rotation.from_rotvec(-v).as_matrix()
        else:rp[:,k-3*len(sk.names)]+=eps;rm[:,k-3*len(sk.names)]-=eps
        numeric=(ik.projected(qp,rp,p)-ik.projected(qm,rm,p))/(2*eps)
        assert np.max(abs(numeric-J[...,k]))<1e-8
    assert np.nanmax(abs(pred-p))<1e-12
    assert np.array_equal(pred[:,owners!=1],d.ReviewedFixedTreeIK(sk,owners,sites).evaluate(q,root)[:,owners!=1])


def test_reviewed_iteration_code_changes_only_evaluation_calls():
    a=ast.parse(textwrap.dedent(inspect.getsource(d.ReviewedFixedTreeIK.solve_diagnosed_batch)))
    b=ast.parse(textwrap.dedent(inspect.getsource(d.ProjectedThoraxIK.solve_diagnosed_batch)))
    for node in ast.walk(b):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='projected':
            node.func.attr='evaluate';node.args.pop(2)
    assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)


def test_native_C_preserves_all_offsets_and_adds_only_three_translations(tmp_path):
    sk,owners,sites,q,root,p=fixture()
    receipt=d.compiler.compile_model(sk,tmp_path/'base.osim',actor_id='synthetic/C',geometry_evidence=dict(status='passed',reference_origin='known'),world_up='Y')
    def asset(path):
        import hashlib
        return dict(path=str(path),sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    def write(path,value):Path(path).write_text(json.dumps(value))
    out=d.export_translation_probe(receipt,tmp_path/'C.osim',asset,write)
    native=d.TranslationProbeNative(out);assert native.cs.getSize()==3*len(sk.names)+6
    delta=np.random.default_rng(8).normal(0,.1,(5,3));T=native.evaluate(d.euler(sk,q),root,delta)
    world,origin=d.selected.forward(sk,q,root);origin[:,1]+=np.einsum('nij,nj->ni',world[:,0],delta)
    assert np.max(abs(T[:,:,:3,:3]-world))<1e-12 and np.max(abs(T[:,:,:3,3]-origin))<1e-12
    assert receipt['model']==asset(tmp_path/'base.osim') and out['geometry']==receipt['geometry']


def test_geometry_empty_site_release_reproduces_selected_anchor_objective():
    sk,owners,sites,q,root,p=fixture();objective=dict(marker_scale_m=.01,offset_prior_m=.02,local_attachment_prior_m=.03)
    w=np.full(5,.2);off=sk.offsets_m.copy();off[1]+=[.03,-.02,.01]
    a=d.selected.selected_anchor_geometry(sk,owners,q,root,p,w,off,sites,objective,('Thorax','LThigh','RThigh'))
    b=d.geometry_update(sk,owners,q,root,p,w,off,sites,objective,('Thorax','LThigh','RThigh'),())
    assert np.max(abs(a[0]-b[0]))<1e-12 and np.max(abs(a[1]-b[1]))<1e-12


def test_projected_solver_recovers_known_free_translation_without_repairs():
    sk,owners,sites,q,root,p=fixture();p[:,owners==1]+=[.03,.07,-.02]
    ik=d.ProjectedThoraxIK(sk,owners,sites)
    result=ik.solve_diagnosed_batch(p,q,root,dict(d.DEFAULT_IK),final_gradient_check=True)
    assert (result[3]>0).all() and result[4].max()<=120 and np.max(abs(result[2]-p))<1e-12
    delta,n=ik.released_translation(result[0],result[1],p)
    assert np.max(abs(delta-[.03,.07,-.02]))<1e-12 and np.array_equal(n,np.full(5,4))


def test_three_action_weights_and_original_roles_are_preserved(tmp_path):
    sk,owners,sites,q,root,p=fixture();names=tuple('m'+str(i) for i in range(len(sites)))
    raws=[pre.RawMotion('test',name,role,names,p,np.arange(5)*.1,np.zeros(p.shape[:2],np.uint8))
          for name,role in [('one','calibration'),('two','calibration'),('squat','validation')]]
    screen=pre.scan_dataset(raws,expected=[(r.actor,r.motion,r.role) for r in raws],
        groups={b:dict(markers=[names[k] for k in np.flatnonzero(owners==i)],interpretation='known synthetic rigid') for i,b in enumerate(sk.names)},
        bilateral={},output=tmp_path/'screen.json')
    world,_=d.selected.forward(sk,q,root)
    cfg=dict(ik=dict(d.DEFAULT_IK),history_max_age_s=.1,calibration_interval_s=.2,calibration_max_iterations=2,
        geometry_stop_m=.0001,calibration_objective=dict(marker_scale_m=.01,offset_prior_m=.02,local_attachment_prior_m=.03))
    result=d.calibrate_three(sk,names,owners,sites,raws,screen,[world]*3,cfg=cfg,calibration_ids=[r.motion for r in raws])
    meta=result[2];assert np.allclose(meta['action_weight_sums'],1/3,atol=1e-15)
    assert raws[2].role=='validation' and meta['original_roles']==['calibration','calibration','validation']
    assert meta['diagnostic_holdout_records_used']==0 and meta['repaired_samples_used']==0
