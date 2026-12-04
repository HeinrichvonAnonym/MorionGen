import sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'utils/motiogen')]
from motiogen.evalkit.rom.geometry import ball_features,frame_from_axes,hinge_flexion,mirror,swing_matrix
from motiogen.evalkit.rom.sets import BallSet,arc,arc_excess,arc_union,direction,interval_excess
from motiogen.evalkit.rom.gold import motion_drivers,read_storage
from motiogen.evalkit.rom.mapping import component_box,grid_axes,map_coordinate,minimal_box


def rot(axis,deg):
    a=np.radians(deg);k=np.asarray(axis,float)/np.linalg.norm(axis);K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K


class GeometryTests(unittest.TestCase):
    def test_swing_takes_down_to_direction(self):
        for d in ([1,0,0],[0,1e-9-1,0],[0.3,0.4,-0.866],[0,0.999,0.0447]):
            d=np.asarray(d)/np.linalg.norm(d)
            np.testing.assert_allclose(swing_matrix(d)@[0,-1,0],d,atol=1e-9)
            np.testing.assert_allclose(swing_matrix(d)@swing_matrix(d).T,np.eye(3),atol=1e-9)
    def test_shoulder_landmark_poses(self):
        down,fwd,up,lat=np.array([0,-1,0.]),np.array([1,0,0.]),np.array([0,1,0.]),np.array([0,0,1.])
        t,p,s=ball_features(down,fwd,'shoulder');self.assertAlmostEqual(float(t),0);self.assertAlmostEqual(float(s),0)
        t,p,s=ball_features(fwd,up,'shoulder');self.assertAlmostEqual(float(t),90);self.assertAlmostEqual(float(p),0)
        t,p,s=ball_features(lat,fwd,'shoulder');self.assertAlmostEqual(float(t),90);self.assertAlmostEqual(float(p),90);self.assertAlmostEqual(float(s),0)
        _,_,s=ball_features(lat,up,'shoulder');self.assertAlmostEqual(float(s),90)
        _,_,s=ball_features(down,lat,'shoulder');self.assertAlmostEqual(float(s),90)
        _,_,s=ball_features(down,-lat,'shoulder');self.assertAlmostEqual(float(s),-90)
        _,_,s=ball_features(down,down,'shoulder');self.assertTrue(np.isnan(s))
    def test_hip_twist_reference_is_posterior(self):
        _,_,s=ball_features(np.array([0,-1,0.]),np.array([-1,0,0.]),'hip');self.assertAlmostEqual(float(s),0)
        _,_,s=ball_features(np.array([0,-1,0.]),np.array([0,0,-1.]),'hip');self.assertAlmostEqual(float(s),90)
    def test_twist_is_invariant_to_segment_rotation_about_itself_only(self):
        d=np.array([0.2,-0.5,0.84]);d/=np.linalg.norm(d);f=np.cross(d,[0,1,0]);f/=np.linalg.norm(f)
        _,_,a=ball_features(d,f,'shoulder');_,_,b=ball_features(d,rot(d,30)@f,'shoulder')
        self.assertAlmostEqual(float(np.mod(b-a,360)),30,places=6)
    def test_mirror_and_frames(self):
        np.testing.assert_allclose(mirror([1,2,3],'l'),[1,2,-3]);np.testing.assert_allclose(mirror([1,2,3],'r'),[1,2,3])
        np.testing.assert_allclose(frame_from_axes([0,2,0],[0,0.4,3]),np.eye(3),atol=1e-12)
        F=frame_from_axes([0.1,2,0],[0.1,0,3]);np.testing.assert_allclose(F@F.T,np.eye(3),atol=1e-12);self.assertAlmostEqual(np.linalg.det(F),1)
        self.assertAlmostEqual(float(hinge_flexion([0,1,0],[0,0,0],[0,-1,0])),0);self.assertAlmostEqual(float(hinge_flexion([0,1,0],[0,0,0],[1,0,0])),90)


class SetTests(unittest.TestCase):
    def test_arcs(self):
        self.assertEqual(arc([350,10,0]),(350.,20.))
        s,w=arc([-170,170]);self.assertAlmostEqual(w,20);self.assertAlmostEqual(arc_excess(175,s,w),0);self.assertAlmostEqual(float(arc_excess(150,s,w)),20)
        s,w=arc_union((0.,10.),(20.,10.));self.assertAlmostEqual(s,0);self.assertAlmostEqual(w,30)
        self.assertEqual(arc_union((0.,360.),(5.,1.)),(0.,360.))
        np.testing.assert_allclose(interval_excess([-1,5,12],[0,10]),[1,0,2])
    def test_cap_set_membership_and_excess(self):
        rng=np.random.default_rng(0);theta=rng.uniform(0,60,40000);phi=rng.uniform(-180,180,40000);psi=rng.uniform(-30,40,40000)
        b=BallSet.fit(theta,phi,psi)
        swing,twist=b.excess(np.array([30,90,30]),np.array([0,0,45]),np.array([0,0,60]))
        self.assertEqual(swing[0],0);self.assertGreater(swing[1],25);self.assertLess(swing[1],32);self.assertAlmostEqual(float(twist[2]),20,delta=2)
        self.assertLess(b.summary()['max_elevation_deg'],60+2*b.swing_tolerance_deg)
        u=b.union(BallSet.fit(np.full(10,120.),np.zeros(10),np.zeros(10)))
        self.assertEqual(u.excess(np.array([120.]),np.array([0.]),np.array([0.]))[0][0],0)
        np.testing.assert_allclose(direction(np.array([0.]),np.array([0.])),[[0,-1,0]],atol=1e-12)



class MappingTests(unittest.TestCase):
    def test_component_box_keeps_the_neutral_branch(self):
        a=grid_axes(5.,60.);X,Y,Z=np.meshgrid(a,a,a,indexing='ij')
        inside=(X**2+Y**2+Z**2<=20.**2)|(((X-50)**2+Y**2+Z**2)<=6.**2)
        r=component_box(inside,[a]*3,[0,0,0],5.)
        self.assertEqual(r['components'],2);self.assertTrue(r['neutral_inside'])
        self.assertEqual(r['box_deg'],[[-25.,25.]]*3);self.assertEqual(r['touches_grid_boundary'],[False]*3)
        i0=12;self.assertGreater(r['sdf_deg'][i0,i0,i0],15);self.assertLess(r['sdf_deg'][22,i0,i0],0)
        r=component_box(inside,[a]*3,[48,0,0],5.);self.assertEqual(r['box_deg'][0],[40.,60.])
    def test_component_box_falls_back_to_nearest_inside(self):
        a=grid_axes(5.,30.);X,Y,Z=np.meshgrid(a,a,a,indexing='ij');inside=(X>=10)
        r=component_box(inside,[a]*3,[0,0,0],5.);self.assertFalse(r['neutral_inside']);self.assertEqual(r['box_deg'][0],[5.,30.])
        self.assertTrue(r['touches_grid_boundary'][0])
    def test_minimal_box_drops_an_aliased_copy(self):
        a=grid_axes(5.,60.);n=len(a);X,Y,Z=np.meshgrid(a,a,a,indexing='ij')
        keys=np.zeros((n,n,n),int)
        core=(np.abs(X)<=10)&(np.abs(Y)<=10)&(np.abs(Z)<=10);keys[core]=np.arange(core.sum())
        alias=(np.abs(X-40)<=10)&(np.abs(Y)<=10)&(np.abs(Z)<=10);keys[alias]=keys[core];inside=core|alias
        lo,hi,box,reached=minimal_box(inside,keys,[a]*3,[0,0,0],1.0,5.)
        self.assertEqual(reached,1.0);self.assertEqual(box,[[-15.,15.]]*3)
    def test_coordinate_sign(self):
        self.assertEqual(map_coordinate(-1,[-45,70]),[-70.,45.]);self.assertEqual(map_coordinate(1,[-50,20]),[-50.,20.])



class MotionDriverTests(unittest.TestCase):
    def test_storage_and_joint_frames(self):
        with tempfile.TemporaryDirectory() as d:
            model=Path(d)/'Model'/'m.osim';model.parent.mkdir();model.write_text('')
            ik=Path(d)/'IK';ik.mkdir()
            for k,rows in enumerate(([0,10,20],[1,30,40])):
                (ik/f't{k}_IK.mot').write_text('Coordinates\nversion=1\ninDegrees=yes\nendheader\ntime\ta\tb\n'+'\t'.join(map(str,rows))+'\n')
            c=read_storage(ik/'t0_IK.mot');self.assertAlmostEqual(float(c['a'][0]),np.radians(10));self.assertEqual(float(c['time'][0]),0)
            m=motion_drivers({'motion_drivers':{'shoulder':{'coordinates':['b','a'],'files':['../IK/*_IK.mot']}}},'shoulder',model)
            np.testing.assert_allclose(np.degrees(m['frames']),[[20,10],[40,30]]);self.assertEqual(len(m['files']),2)
            self.assertIsNone(motion_drivers({},'shoulder',model))


class ConstraintTests(unittest.TestCase):
    def test_feature_vectors_invert_ball_features(self):
        from motiogen.evalkit.rom.mapping import feature_vectors
        rng=np.random.default_rng(1);t=rng.uniform(0,175,500);p=rng.uniform(-180,180,500);s=rng.uniform(-180,180,500)
        for joint in ('shoulder','hip'):
            d,f=feature_vectors(t,p,s,joint);tt,pp,ss=ball_features(d,f,joint)
            np.testing.assert_allclose(tt,t,atol=1e-6);np.testing.assert_allclose(np.mod(ss-s+180,360)-180,0,atol=1e-6)
            far=t>1e-3;np.testing.assert_allclose(np.mod(pp[far]-p[far]+180,360)-180,0,atol=1e-5)
    def test_membership_is_continuous_at_the_hanging_pose(self):
        # ISB Y-X-Y is singular at the hanging pose; the swing-twist split must not be.
        from motiogen.evalkit.rom.sets import inside
        rng=np.random.default_rng(2);n=60000
        b=BallSet.fit(rng.uniform(0,40,n),rng.uniform(-180,180,n),rng.uniform(-20,20,n))
        phi=np.linspace(-180,180,73)
        for theta in (0.,0.05,0.5,2.):
            self.assertTrue(inside(b,np.full(73,theta),phi,np.zeros(73),3.2).all())
            self.assertFalse(inside(b,np.full(73,theta),phi,np.full(73,40.),3.2).any())
    def test_set_field_gradient_matches_finite_differences(self):
        from motiogen.evalkit.rom.constraint import SetField
        a=grid_axes(2.5,30.);X,Y,Z=np.meshgrid(a,a,a,indexing='ij');sdf=12-np.sqrt(X**2+0.5*Y**2+2*Z**2)
        field=SetField(sdf,a);rng=np.random.default_rng(3);q=rng.uniform(-25,25,(200,3))
        value,gradient=field(q);exact=12-np.sqrt(q[:,0]**2+0.5*q[:,1]**2+2*q[:,2]**2)
        self.assertLess(np.abs(value-exact).max(),.5)
        h=1e-4;numeric=np.stack([(field(q+h*e)[0]-field(q-h*e)[0])/(2*h) for e in np.eye(3)],axis=1)
        frac=np.mod((q+30)/2.5,1);on_face=(np.minimum(frac,1-frac)<1e-3).any(1)
        np.testing.assert_allclose(gradient[~on_face],numeric[~on_face],atol=1e-6)
        np.testing.assert_allclose(field(a[[3,5,7]][None].repeat(1,0))[0],[sdf[3,5,7]],atol=1e-9)
    def test_trajectory_set_residual_jacobian(self):
        from motiogen.evalkit.k.trajectory_objective import TrajectoryObjective
        from motiogen.evalkit.rom.constraint import SetField
        a=grid_axes(2.5,60.);X,Y,Z=np.meshgrid(a,a,a,indexing='ij');field=SetField(10-np.sqrt(X**2+Y**2+Z**2),a)
        n,q=5,4;target=np.zeros((n,q));times=np.arange(n)*.1
        obj=TrajectoryObjective(lambda i,row:row,target,times,np.ones(q),np.arange(q),1.,0.,np.full(q,-1.),np.full(q,1.),
                                set_constraints=[([1,2,3],field)],set_margin=2.5,set_weight=10.,set_scale=5.)
        rng=np.random.default_rng(4);x=np.deg2rad(rng.uniform(-14,14,(n,q))).ravel()
        r=obj.residual(x);J=obj.jacobian(x).toarray();self.assertEqual(J.shape,(len(r),n*q))
        h=1e-7;numeric=np.stack([(obj.residual(x+h*e)-obj.residual(x-h*e))/(2*h) for e in np.eye(n*q)],axis=1)
        rows=slice(len(r)-n,len(r));np.testing.assert_allclose(J[rows],numeric[rows],rtol=1e-4,atol=1e-4)
        inside=np.zeros_like(x);self.assertEqual(float(np.abs(obj.set_residual(inside)).max()),0.)
        self.assertGreater(obj.set_residual(np.full_like(x,np.deg2rad(13))).min(),0)


class AttributionTests(unittest.TestCase):
    def acceptance(self,metrics):
        return {'native':{'required':[{'metric':m,'status':'failed'} for m in metrics],'temporal':[],'full_window_coverage':[]}}
    def score(self,metrics):
        full={'directions_deg':{},'joint_angles_deg':{},'positions_cm':{'p':{}}}
        for m in metrics:
            kind,name=m.split('/')[:2]
            (full['positions_cm']['p'] if kind=='positions_cm' else full[kind])[name]={'world':{'p95':9.}} if kind=='positions_cm' else {'p95':9.}
        return {'comparisons':{pair:{'full':full} for pair in ('D-R','F-D','F-R')}}
    def test_gold_and_v1_classes(self):
        from motiogen.evalkit.k.actor_prior.attribution import classify
        metrics=['directions_deg/right_upper_arm','joint_angles_deg/right_knee','directions_deg/left_foot_axis','directions_deg/left_thigh']
        w={'right_knee':{'excess_p95_deg':12.},
           'rom_sets':{'shoulder_r':{'excess_p95_deg':8.,'metrics':['right_upper_arm','right_forearm','right_elbow','right_wrist']},
                       'hip_l':{'excess_p95_deg':1.,'metrics':['left_thigh','left_shank']}}}
        s,a=self.score(metrics),self.acceptance(metrics)
        gold=classify(s,a,a,['left_foot'],w,gold_contract=True)['metrics']
        self.assertEqual({m:v['class'] for m,v in gold.items()},{'directions_deg/right_upper_arm':'non_physiological_input',
            'joint_angles_deg/right_knee':'non_physiological_input','directions_deg/left_foot_axis':'fit_residual','directions_deg/left_thigh':'fit_residual'})
        v1=classify(s,a,a,['left_foot'],w)['metrics']
        self.assertEqual({m:v['class'] for m,v in v1.items()},{'directions_deg/right_upper_arm':'fit_residual',
            'joint_angles_deg/right_knee':'contract_limited','directions_deg/left_foot_axis':'contract_limited','directions_deg/left_thigh':'fit_residual'})


class XAuditTests(unittest.TestCase):
    contract={'coordinates':{'knee_angle_r':{'range_deg':[-9.5,139.2]},'ankle_angle_r':{'range_deg':[-50,50]},
                             'subtalar_angle_r':{'range_deg':[-15,35],'locked':False},'wrist_flex_r':{'range_deg':[-70,70],'locked':True},
                             'elbow_flex_r':{'range_deg':[0,150]}}}
    box={'knee_angle_r':(0.,120.,False),'ankle_angle_r':(-40.,30.,False),'subtalar_angle_r':(-20.,20.,True),
         'wrist_flex_r':(-70.,70.,True),'elbow_flex_r':(0.,150.,False)}
    def test_truncation_flags_only_limits_narrower_than_gold(self):
        from motiogen.evalkit.rom.x_audit import truncation,locked_mismatch
        labels=['knee_angle_r','ankle_angle_r','subtalar_angle_r','elbow_flex_r']
        q=np.array([[120.,0,0,150],[119.7,30,0,0],[60,-39.8,0,75],[0.2,29.4,0,149.8]])
        t=truncation(q,labels,self.box,self.contract,.5)
        self.assertEqual(sorted(t),['ankle_angle_r:lower','ankle_angle_r:upper','knee_angle_r:lower','knee_angle_r:upper'])
        np.testing.assert_array_equal(t['knee_angle_r:upper'],[True,True,False,False])
        np.testing.assert_array_equal(t['knee_angle_r:lower'],[False,False,False,True])
        np.testing.assert_array_equal(t['ankle_angle_r:upper'],[False,True,False,False])
        np.testing.assert_array_equal(t['ankle_angle_r:lower'],[False,False,True,False])
        self.assertEqual(locked_mismatch(self.box,self.contract),['subtalar_angle_r'])
    def test_segments_and_residual_evidence(self):
        from motiogen.evalkit.rom.x_audit import segments,residual_evidence,distal_columns
        times=np.arange(8)*.01;mask=np.array([0,1,1,0,0,1,0,0],bool)
        self.assertEqual(segments(mask,times),[[.01,.02,2],[.05,.05,1]]);self.assertEqual(segments(~np.ones(3,bool),times),[])
        names=['r_shank_antprox','r_ank_lat','l_shank_antprox','r_foot_toe','r_thigh_ant']
        self.assertEqual(distal_columns('knee_angle_r',names,{'knee_angle':['shank_','ank_']}),[0,1])
        knee=np.array([100,120,120,115,60,120,112,20.]);q=knee[:,None]
        err=np.full((8,5),.01);err[mask,:2]=.03;valid=np.ones((8,5),bool)
        ev=residual_evidence('knee_angle_r:upper',mask,q,['knee_angle_r'],self.box,err,valid,names,{'knee_angle':['shank_','ank_']},10.)
        self.assertEqual((ev['markers'],ev['pinned_frames'],ev['near_frames']),(2,3,2))
        self.assertAlmostEqual(ev['pinned_median_m'],.03);self.assertAlmostEqual(ev['near_median_m'],.01)


class ReferenceScreenTests(unittest.TestCase):
    EXCLUDE={'hinges':['left_knee','right_knee'],'sets':['hip_l','hip_r']}
    @staticmethod
    def w(p95):return {'excess_p95_deg':p95,'excess_max_deg':p95+1,'frames_outside':3,'frames':10}
    def test_only_listed_witnesses_above_target_discard(self):
        from motiogen.evalkit.rom.reference_screen import decide
        hinges={'left_knee':self.w(5.),'right_knee':self.w(0.),'left_foot':self.w(40.)}
        sets={'hip_l':self.w(0.),'hip_r':self.w(0.),'shoulder_l':self.w(40.)}
        self.assertEqual(decide(hinges,sets,self.EXCLUDE,5.),[])
        hinges['right_knee']=self.w(5.01)
        self.assertEqual([r['witness'] for r in decide(hinges,sets,self.EXCLUDE,5.)],['right_knee'])
        sets['hip_l']=self.w(29.6)
        self.assertEqual([r['witness'] for r in decide(hinges,sets,self.EXCLUDE,5.)],['right_knee','hip_l'])
    def test_missing_or_inexact_witness_is_an_error(self):
        from motiogen.evalkit.rom.reference_screen import decide
        sets={'hip_l':self.w(0.),'hip_r':self.w(0.)}
        with self.assertRaises(ValueError):decide({'left_knee':self.w(0.)},sets,self.EXCLUDE,5.)
        with self.assertRaises(ValueError):decide({'left_knee':self.w(0.),'right_knee':{'not_single_coordinate':True}},sets,self.EXCLUDE,5.)
    def test_reference_points_follow_the_scoring_source_map(self):
        from motiogen.evalkit.rom.reference_screen import reference_points
        names=['Hips','LeftUpLeg','LeftLeg','LeftFoot','LeftToeBase']
        P=np.arange(2*len(names)*3,dtype=float).reshape(2,len(names),3)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'r.npz';np.savez(path,positions=P,names=np.array(names),times=np.array([0.,.1]))
            positions,keys=reference_points(path)
        for key,source in [('left_hip','LeftUpLeg'),('left_knee','LeftLeg'),('left_ankle','LeftFoot'),('left_foot','LeftToeBase')]:
            np.testing.assert_array_equal(positions[:,keys.index(key)],P[:,names.index(source)])
        self.assertTrue(np.isnan(positions[:,keys.index('right_knee')]).all())
    def test_apply_drops_every_route_of_a_discarded_window(self):
        import json
        from motiogen.evalkit.rom.reference_screen import apply
        rows=[{'key':k,'reference':f'/r/{k}.npz','receipt':f'/a/{k}.json'} for k in ('000','074')]
        index={'rows':rows,'excluded_windows':{'074':{'actor_id':'x','reasons':[{'witness':'hip_l'}]}}}
        route=lambda k,m,actor=None:{'key':k,'method':m,'reference':f'/r/{k}.npz','actor_prior':actor or f'/a/{k}.json'}
        routes=[route(k,m) for k in ('000','074') for m in ('ardy','dart')]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'index.json';path.write_text(json.dumps(index))
            kept,dropped=apply(routes,path)
            self.assertEqual([(r['key'],r['method']) for r in kept],[('000','ardy'),('000','dart')])
            self.assertEqual(dropped['074']['routes'],['074_ardy','074_dart'])
            with self.assertRaises(ValueError):apply(routes+[route('099','ardy')],path)
            with self.assertRaises(ValueError):apply([route('000','ardy','/a/other.json')],path)


class TwistWitnessTests(unittest.TestCase):
    """Analytic leg in the tibia frame: knee flexes about x, ankle about x, subtalar about the shank axis."""
    @staticmethod
    def rx(d):
        c,s=np.cos(np.radians(d)),np.sin(np.radians(d));return np.array([[1,0,0],[0,c,-s],[0,s,c]])
    @staticmethod
    def rz(d):
        c,s=np.cos(np.radians(d)),np.sin(np.radians(d));return np.array([[c,-s,0],[s,c,0],[0,0,1]])
    def leg(self,k,a,q):
        s0=np.array([0.,0.,-.4]);u=self.rx(k)@np.array([0.,0.,-.45]);g=self.rz(q)@self.rx(a)@np.array([0.,.15,-.05])
        return u,s0,g
    def build(self,q_range):
        from motiogen.evalkit.rom.twist_witness import STEP_DEG,descriptors
        K,A,Q=(np.arange(lo,hi+1e-9,STEP_DEG) for lo,hi in ((20,60),(-10,30),q_range))
        u=np.array([self.leg(k,0,0)[0] for k in K]);s0=self.leg(0,0,0)[1]
        g=np.array([[self.leg(0,a,q)[2] for q in Q] for a in A])
        return descriptors(u,s0,g)
    def setUp(self):
        self.desc=self.build((-15,35))
    def frames(self,poses,rotation=np.eye(3),extra_yaw=0.):
        t,s,f=[],[],[]
        for k,a,q in poses:
            u,s0,g=self.leg(k,a,q);g=self.rz(extra_yaw)@g
            t.append(rotation@u);s.append(rotation@s0);f.append(rotation@g)
        return np.array(t),np.array(s),np.array(f)
    def test_in_contract_poses_are_feasible_under_any_rotation(self):
        from motiogen.evalkit.rom.twist_witness import infeasible
        rotation=self.rz(73)@self.rx(-31)
        poses=[(25.3,-7.1,-14.2),(40,10,5),(58.7,29.4,34.6)]
        self.assertFalse(infeasible(self.desc,*self.frames(poses,rotation),5.).any())
    def test_foot_yaw_beyond_subtalar_and_bound_is_infeasible(self):
        from motiogen.evalkit.rom.twist_witness import infeasible
        poses=[(45,10,30)]
        self.assertFalse(infeasible(self.desc,*self.frames(poses,extra_yaw=4.),5.).any())
        self.assertTrue(infeasible(self.desc,*self.frames(poses,extra_yaw=60.),5.).all())
    def test_mirror_image_is_not_confused_with_the_pose(self):
        from motiogen.evalkit.rom.twist_witness import infeasible
        desc=self.build((0,35))
        t,s,f=self.frames([(45,10,30)]);mirror=np.diag([-1.,1.,1.])
        self.assertFalse(infeasible(desc,t,s,f,5.).any())
        self.assertTrue(infeasible(desc,t@mirror,s@mirror,f@mirror,5.).all())
    def test_screen_discards_only_listed_legs_above_the_union_fraction(self):
        from motiogen.evalkit.rom.reference_screen import decide_twist
        w=lambda x:{'proves_p95_above_e':x>.15,'fraction':x,'union_fraction':.15,'frames_infeasible':int(x*100),'frames':100}
        twists={'left':w(.805),'right':w(.124)}
        self.assertEqual([r['witness'] for r in decide_twist(twists,['left','right'])],['left_leg_twist'])
        self.assertEqual(decide_twist(twists,['right']),[])


if __name__=='__main__':unittest.main()
