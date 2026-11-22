"""Source geometry evidence must not fabricate per-foot GT or switch timing."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.han_measurement import containment,author_hints


def test_projection_is_rigid_invariant_and_all_foot_points_must_fit():
    plate=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    points=np.array([[[.2,.3,.1],[.8,.3,.1],[.5,.8,.12]],[[.2,.3,.1],[1.01,.3,.1],[.5,.8,.1]]])
    np.testing.assert_array_equal(containment(points,plate),[True,False])
    r=Rotation.from_euler('xyz',[.3,-.9,.7]).as_matrix();t=np.array([4.,2.,-3.])
    np.testing.assert_array_equal(containment(points@r.T+t,plate@r.T+t),[True,False])
    points[0,0]=np.nan
    assert not containment(points,plate).any()


def test_publisher_hints_do_not_become_half_record_switches_or_action_exclusions():
    walking=author_hints('s002','walk',1)
    assert walking['feet']=={'foot_l':[2],'foot_r':[1,3]}
    assert 'timing not inherited' in walking['notes'][0]
    dog=author_hints('s003','dog',1)
    assert dog['hands']=={'hand_l':[5],'hand_r':[3]}
    static=author_hints('s005','static',1)
    assert static['feet']=={'foot_l':None,'foot_r':None}
    assert 'unknown does not exclude' in static['meaning']
def test_cop_ambiguity_persists_with_fixed_per_foot_force_and_total_wrench():
    import numpy as np
    from motiogen.evalkit.x.identifiability import fixed_force_cop_ranges
    from motiogen.evalkit.x.solver import Contact
    basis=np.tile([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],(2,1,1))
    contacts=[]
    for side,x in [('l',-.2),('r',.2)]:
        ref=np.tile([x,0.,0.],(2,1));v=ref[:,None]+np.array([[-.05,0.,-.1],[-.05,0.,.1],[.05,0.,.1],[.05,0.,-.1]])
        contacts.append(Contact(dict(id=side,kind='foot',contact_type='unilateral_region',plane_normal=[0,1,0],plane_point_m=[0,0,0]),np.ones(2,bool),ref,basis,v))
    force=np.tile([[0.,500.,0.],[0.,500.,0.]],(2,1,1));moment=np.zeros_like(force);com=np.tile([0.,1.,0.],(2,1))
    bounds=fixed_force_cop_ranges(contacts,force,moment,com,1000.,0)
    for row,x in zip(bounds,[-.2,.2]):
        np.testing.assert_allclose(row['cop_x_bounds_m'],[x-.05,x+.05],atol=1e-7)
        np.testing.assert_allclose(row['cop_z_bounds_m'],[-.1,.1],atol=1e-7)


def test_measured_contact_feasibility_keeps_outside_region_evidence():
    from motiogen.evalkit.x.contact_audit import measured_feasibility
    from motiogen.evalkit.x.solver import Contact
    from motiogen.evalkit.x.wrench import WrenchSeries
    t=np.linspace(0,.1,11);n=len(t);ref=np.zeros((n,3));basis=np.tile([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],(n,1,1))
    desc=dict(id='foot',body='foot',support='ground',assignment_evidence='analytic known source',kind='foot',contact_type='unilateral_region',plane_normal=[0,1,0],plane_point_m=[0,0,0])
    vertices=np.tile([[-.1,0.,-.05],[-.1,0.,.05],[.1,0.,.05],[.1,0.,-.05]],(n,1,1))
    c=Contact(desc,np.ones(n,bool),ref,basis,vertices)
    w=WrenchSeries(t,np.tile([[[0.,100.,0.]]],(n,1,1)),np.zeros((n,1,3)),ref[:,None],np.ones((n,1),bool),np.ones((n,1),bool),[desc]).validate()
    result,_=measured_feasibility(w,[c],100.,1.)
    assert result['contacts'][0]['contact_cone_force_projection_rmse_bw']<1e-7
    w.moment[:,:,2]=20.
    result,projections=measured_feasibility(w,[c],100.,1.)
    row=result['contacts'][0]
    assert row['loaded_COP_outside_unexpanded_region_samples']==n
    assert row['contact_cone_moment_projection_rmse_bwh']>.05
    assert result['source_exclusion_permitted'] is False
    assert 'not a candidate' in projections[0].metadata['role']


def test_independent_mesh_envelope_and_unequal_vertex_contact_roundtrip(tmp_path):
    from motiogen.evalkit.x.sole_geometry import planar_envelope
    from motiogen.evalkit.x.experiment import save_contacts,load_contacts
    from motiogen.evalkit.x.solver import Contact
    points=np.array([[-.1,-.02,-.05],[-.1,.01,.05],[.2,.03,.05],[.2,.04,-.05],[0.,.2,0.]])
    polygon,meta=planar_envelope(points)
    assert len(polygon)==4 and np.all(polygon[:,1]==-.02)
    assert abs(meta['projected_area_m2']-.03)<1e-12
    t=np.linspace(0,1,5);basis=np.tile(np.eye(3),(len(t),1,1));contacts=[]
    for i,v in enumerate([polygon,polygon[:3]]):
        desc=dict(id=str(i),body='foot',kind='foot',contact_type='unilateral_region',state_evidence='analytic known input',support_region_evidence='independent geometry')
        contacts.append(Contact(desc,np.ones(len(t),bool),np.zeros((len(t),3)),basis,np.tile(v,(len(t),1,1))))
    path=tmp_path/'contacts.npz';save_contacts(contacts,t,path)
    restored=load_contacts(path,t)
    assert [c.vertices.shape[1] for c in restored]==[4,3]
    for before,after in zip(contacts,restored):np.testing.assert_array_equal(before.vertices,after.vertices)
