from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'python/scripts')]
from motiogen.evalkit.alignment.articulated import FixedSkeleton,compile_osim,NativeOSIM
from motiogen.evalkit.alignment.declared_validation import known_states,source_fk,compare_frames,source_split
from motiogen.evalkit.alignment.transforms import numerical_precision
from motiogen.evalkit.alignment.bvh_source import reexpress_coordinates,read as read_native
from scipy.spatial.transform import Rotation
from osim_actor_alignment import action_key


class DeclaredValidation(unittest.TestCase):
    def test_A_raw_reference_does_not_inherit_K_missingness_policy(self):
        from python.tests.test_alignment_source_consistency import source
        from motiogen.degradation.reference import read_bvh,read_bvh_native
        from motiogen.evalkit.alignment.source_consistency import inspect_scene_domain
        text=source().replace(' 100 0 0 0 0 ',' 3.08352e26 0 0 0 0 ')
        native=read_bvh_native(text);legacy=read_bvh(text)
        self.assertTrue(np.isfinite(native.positions).all())
        self.assertFalse(np.isfinite(legacy.positions).any())
        aligned=read_native(text.encode(),'test/raw')
        np.testing.assert_array_equal(aligned['reference'][...,:3,3],native.positions)
        self.assertFalse(inspect_scene_domain(text,100.)['scene_domain_passed'])

    def test_chart_change_preserves_native_rotation_without_calibrating_frames(self):
        q=np.array([[[.4,.3,.2]],[[1.,-1.,.6]],[[.2,1.5707963267948966,.4]]])
        raw={'names':['Head'],'parents':[-1],'orders':['XYZ'],'angles_rad':q,'family':'test'}
        value=reexpress_coordinates(raw,['Head'],[-1],['ZXY'])
        np.testing.assert_allclose(Rotation.from_euler('ZXY',value['angles_rad'][:,0]).as_matrix(),
                                   Rotation.from_euler('XYZ',q[:,0]).as_matrix(),atol=2e-15,rtol=0)
        np.testing.assert_array_equal(raw['angles_rad'],q)
        self.assertEqual(value['coordinate_reexpressed_parts'],['Head'])
        with self.assertRaises(ValueError):reexpress_coordinates(raw,['Neck'],[-1],['XYZ'])

    def test_two_action_source_has_disjoint_recordings_without_inventing_more_actions(self):
        rows=[{'member':f'S01/PLNS01P{p:02}R{r:02}.bvh'} for p in (1,2) for r in (1,2,3)]
        cal,val=source_split(rows,action_key)
        self.assertEqual(len(cal),2);self.assertEqual(len(val),4)
        self.assertFalse({r['member'] for r in cal}&{r['member'] for r in val})
        single=[{'member':f'S01/PLNS01P01R{r:02}.bvh'} for r in range(1,6)]
        cal,val=source_split(single,action_key)
        self.assertEqual(len(cal),2);self.assertEqual(len(val),3)
        self.assertEqual(len({action_key(r) for r in cal+val}),1)

    def test_native_osim_and_end_to_end_negative_controls(self):
        names=('Hips','Spine','Shoulder','Neck','Head')
        parents=(-1,0,1,1,3);orders=('ZXY',)*5
        offsets=np.array([[0,0,0],[0,.3,0],[.15,.2,0],[0,.2,0],[0,.12,0]])
        q,root=known_states(5,7,8,.01,.001)
        reference=source_fk(names,parents,orders,offsets,q,root)
        precision=numerical_precision(dtype='float64',operations=4096,coordinate_scale_m=100.)
        evidence={'status':'passed','reference_origin':'test_only'}
        with tempfile.TemporaryDirectory(dir=ROOT/'develop_logs/test_runs') as folder:
            def evaluate(tag,os,order=orders,qs=q):
                model=compile_osim(FixedSkeleton(names,parents,os,order),Path(folder)/(tag+'.osim'),actor_id='test/actor',geometry_evidence=evidence)
                return compare_frames(NativeOSIM(model).evaluate(qs,root),reference,parents,precision)['status']
            self.assertEqual(evaluate('valid',offsets),'passed')
            wrong=offsets.copy();wrong[2,0]+=.01
            self.assertEqual(evaluate('wrong_geometry',wrong),'failed')
            self.assertEqual(evaluate('wrong_axis',offsets,('ZXY','XYZ','ZXY','ZXY','ZXY')),'failed')
            zero=q.copy();zero[:,3,0]+=.02
            self.assertEqual(evaluate('wrong_zero',offsets,qs=zero),'failed')
            drift=q.copy();drift[len(q)//2:,3,0]+=.02
            self.assertEqual(evaluate('per_action_drift',offsets,qs=drift),'failed')
            model=compile_osim(FixedSkeleton(names,parents,offsets,orders),Path(folder)/'world_Y.osim',actor_id='test/actor',geometry_evidence=evidence,world_up='Y')
            self.assertEqual(model['world_up'],'Y')
            self.assertIsNotNone(ET.parse(model['model']['path']).getroot().find('Model/gravity'))
            evaluator=NativeOSIM(model);zero=np.zeros((2,5,3));world=np.array([[0.,1.,0.],[0.,2.,0.]])
            poses=evaluator.evaluate(zero,world)
            np.testing.assert_allclose(poses[1,:,:3,3]-poses[0,:,:3,3],np.tile([0.,1.,0.],(5,1)),atol=1e-15,rtol=0)
            self.assertGreater(poses[0,4,1,3],poses[0,0,1,3])
            np.testing.assert_array_equal([evaluator.model.getGravity().get(i) for i in range(3)],[0.,-9.80665,0.])


if __name__=='__main__':unittest.main()
