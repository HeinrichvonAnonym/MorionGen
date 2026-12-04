import json,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'utils/motiogen')]
from motiogen.evalkit.k.actor_prior.attribution import candidate_secondary,classify


def score(fd):
    full={'directions_deg':{'right_foot_axis':{'p95':fd}},'positions_cm':{'trunk':{'pelvis_mid':{'world':{'p95':fd}}}}}
    return {'comparisons':{p:{'full':full} for p in ('D-R','F-D','F-R')},
            'head_neck_rotation_comparisons':{p:{'full':{'p95':0.}} for p in ('D-R','F-D','F-R')}}


def acceptance(*metrics):
    body=lambda:{'required':[{'metric':m,'status':'target_failed'} for m in metrics if '_deg_s' not in m],
                 'temporal':[{'metric':m,'status':'failed'} for m in metrics if '_deg_s' in m]}
    return {'D_clock':body(),'R_clock':body()}


class AttributionTests(unittest.TestCase):
    foot,pelvis='directions_deg/right_foot_axis','positions_cm/pelvis_mid/world'
    def test_grouped_position_lookup_and_temporal_misses(self):
        rate,thigh='right_foot_axis/direction_rate_vector_error_deg_s','right_thigh/direction_rate_vector_error_deg_s'
        out=classify(score(0.),acceptance(self.pelvis,rate,thigh),acceptance(self.pelvis,rate,thigh),['right_foot'])
        self.assertEqual(out['metrics'][self.pelvis]['class'],'input_transport')
        self.assertEqual(out['metrics'][rate]['class'],'contract_limited')
        self.assertEqual(out['metrics'][thigh]['class'],'fit_residual')
    def test_export_only_miss_is_interpolation(self):
        out=classify(score(9.),acceptance(),acceptance(self.foot),['right_foot'])
        self.assertEqual(out['metrics'][self.foot]['class'],'interpolation')
    def test_fit_reproducing_input_is_input_transport_even_on_secondary(self):
        out=classify(score(0.),acceptance(self.foot),acceptance(self.foot),['right_foot'])
        self.assertEqual(out['metrics'][self.foot]['class'],'input_transport')
        self.assertEqual(out['metrics'][self.foot]['clocks'],['D_clock','R_clock'])
    def test_secondary_target_is_contract_limited_and_others_fit_residual(self):
        out=classify(score(9.),acceptance(self.foot,self.pelvis),acceptance(self.foot,self.pelvis),['right_foot'])
        self.assertEqual(out['metrics'][self.foot]['class'],'contract_limited')
        self.assertEqual(out['metrics'][self.pelvis]['class'],'fit_residual')
        self.assertEqual(classify(score(9.),acceptance(self.foot),acceptance(self.foot))['classes'],['fit_residual'])
    def test_range_witness_above_target_is_contract_limited(self):
        knee='joint_angles_deg/right_knee'
        proven={'right_knee':{'excess_p95_deg':24.8}};small={'right_knee':{'excess_p95_deg':3.}}
        self.assertEqual(classify(score(9.),acceptance(knee),acceptance(knee),[],proven)['metrics'][knee]['class'],'contract_limited')
        self.assertEqual(classify(score(9.),acceptance(knee),acceptance(knee),[],small)['metrics'][knee]['class'],'fit_residual')
        self.assertEqual(classify(score(9.),acceptance(knee),acceptance(knee),[],{'error':'x'})['metrics'][knee]['class'],'fit_residual')
    def test_coordinated_candidate_inherits_base_secondary(self):
        pool={'candidates':{'a':{'refinement':{'secondary_targets':['left_foot']}}}}
        self.assertEqual(candidate_secondary(pool,'a__coordinated'),['left_foot'])
        self.assertEqual(candidate_secondary(pool,'b'),[])


class PoolRevisionTests(unittest.TestCase):
    def test_revision_two_only_adds_contract_derived_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=[Path(tmp)/f'r{r}.json' for r in (1,2)]
            for r,p in zip((1,2),paths):
                subprocess.run([sys.executable,str(ROOT/'python/scripts/actor_prior_pool.py'),'--revision',str(r),'--output',str(p)],check=True,capture_output=True)
            v1,v2=(json.loads(p.read_text()) for p in paths)
        self.assertEqual(v2['revision'],2)
        expected=v2['derivation']['revision_2']['secondary_points']
        for name in ('han_native','rajagopal_base'):
            coordinates=json.loads((ROOT/f'config/evalkit_actor_prior_v1/contracts/{name}.json').read_text())['coordinates']
            self.assertTrue(coordinates['subtalar_angle_l']['locked'] and coordinates['subtalar_angle_r']['locked'])
        self.assertEqual(expected,['left_foot','right_foot'])
        def strip(value):
            if isinstance(value,dict):
                return {k:strip(v) for k,v in value.items() if k not in ('secondary_targets','rotation_fallback','revision','revision_2')}
            return strip_list(value) if isinstance(value,list) else value
        strip_list=lambda v:[strip(x) for x in v]
        self.assertEqual(strip(v1),strip(v2))
        for c in v2['candidates'].values():
            self.assertEqual(c['rotation_fallback'],'geodesic_projection')
            self.assertEqual(c['refinement']['secondary_targets'],expected)

    def test_revision_three_only_merges_spelled_out_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=[Path(tmp)/f'r{r}.json' for r in (2,3)]
            for r,p in zip((2,3),paths):
                subprocess.run([sys.executable,str(ROOT/'python/scripts/actor_prior_pool.py'),'--revision',str(r),'--output',str(p)],check=True,capture_output=True)
            v2,v3=(json.loads(p.read_text()) for p in paths)
        self.assertEqual(v3['revision'],3)
        self.assertEqual(set(v2['candidates'])-set(v3['candidates']),{'rig_arm_domain_centres'})
        self.assertEqual(list(v3['candidates']),[n for n in v2['candidates'] if n in v3['candidates']])
        for name,c in v3['candidates'].items():self.assertEqual(c,v2['candidates'][name])
        for key in v2:
            if key not in ('candidates','derivation','revision'):self.assertEqual(v3[key],v2[key])
        self.assertIn('rig_arm_domain_centres',v3['derivation']['merges']['balanced_targets']['k4_members'])
        self.assertEqual(json.loads((ROOT/'config/evalkit_actor_prior_v1/k5_pool_v3.json').read_text())['candidates'],v3['candidates'])

    def test_revision_four_only_reevaluates_locks_on_gold_contracts(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=[Path(tmp)/f'r{r}.json' for r in (3,4)]
            for r,p in zip((3,4),paths):
                subprocess.run([sys.executable,str(ROOT/'python/scripts/actor_prior_pool.py'),'--revision',str(r),'--output',str(p)],check=True,capture_output=True)
            v3,v4=(json.loads(p.read_text()) for p in paths)
        self.assertEqual(v4['revision'],4)
        for name in ('han_gold_v1','rajagopal_gold_v1'):
            coordinates=json.loads((ROOT/f'config/evalkit_actor_prior_v1/contracts/{name}.json').read_text())['coordinates']
            self.assertFalse(coordinates['subtalar_angle_l']['locked'] or coordinates['subtalar_angle_r']['locked'])
        self.assertEqual(list(v4['candidates']),list(v3['candidates']))
        restored=v3['derivation']['contract_locked_refinement_coordinates_removed']
        self.assertEqual(v4['derivation']['contract_locked_refinement_coordinates_removed'],{})
        def strip(value,path=''):
            if isinstance(value,dict):
                return {k:strip(v,f'{path}/{k}') for k,v in value.items() if k!='secondary_targets'}
            if isinstance(value,list) and path.endswith('active_coordinates'):
                return [v for v in value if 'subtalar' not in v]
            return value
        self.assertEqual(strip(v4['candidates'],'/candidates'),strip(v3['candidates'],'/candidates'))
        self.assertEqual(strip(v4['coordinated_export_variants']),strip(v3['coordinated_export_variants']))
        for path,names in restored.items():
            node=v4
            for part in path.strip('/').split('/'):node=node[part]
            self.assertTrue(set(names)<=set(node))
        def secondaries(value):
            if isinstance(value,dict):
                return ([value['secondary_targets']] if 'secondary_targets' in value else [])+[s for v in value.values() for s in secondaries(v)]
            return []
        found=secondaries(v4['candidates'])+secondaries(v4['coordinated_export_variants'])
        self.assertTrue(found and all(s==[] for s in found))
        self.assertEqual(json.loads((ROOT/'config/evalkit_actor_prior_v1/k5_pool_v4.json').read_text())['candidates'],v4['candidates'])


if __name__=='__main__':unittest.main()
