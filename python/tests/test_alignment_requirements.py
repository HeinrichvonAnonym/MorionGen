import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from motiogen.evalkit.alignment.artifacts import asset, identity, write_new
from motiogen.evalkit.alignment.requirements import checked_requirements, reconcile


class RequirementsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        model = self.root / 'model.osim'
        model.write_text('identity-only fixture; no kinematic qualification')
        self.model = asset(model)
        methods = ['ardy', 'chois', 'closd', 'dart', 'kimodo', 'motionlcm', 'omnicontrol', 'primal']
        protocol = {'gold_sources': [{'id': name} for name in ('collaborate_bvh', 'han_native_osim', 'han_optical', 'orthoload')],
                    'baseline_representations': {name: {} for name in methods}}
        required = {}
        for row in protocol['gold_sources']:
            for prefix in ('gold:', 'actor_catalog:'):
                required[prefix + row['id']] = {'source': row['id'], 'protocol': identity(protocol)}
        for method in methods:
            for prefix in ('baseline:', 'actor_compatibility:'):
                required[prefix + method] = {'method': method, 'protocol': identity(protocol)}
        required['scope:independent_acceptance_inventory'] = {'protocol': identity(protocol)}
        for actor_id in ('bvh/A/0123456789ab', 'bvh/B/abcdef012345', 'han/s001/s001_split0'):
            required['actor:' + actor_id] = {'actor_id': actor_id, 'model': self.model,
                'kind': 'legacy_model_candidate; natural actor reconciliation required'}
        self.legacy = {'schema': 'osim-alignment-run-registration-v1', 'protocol': protocol, 'required_objects': required}
        admission = self.save('bvh_admission', {
            'actors': [{'actor_id': name, 'decision': decision, 'reason': 'registered_source_evidence'}
                       for name, decision in [('A', 'admit'), ('B', 'exclude'), ('C', 'admit')]],
            'records': [{'actor_id': 'B', 'decision': 'exclude'}], 'counts': {'original_files': 3},
        })
        self.catalog = {'actors': {}, 'inputs': {'admission': admission},
                        'records': [{'actor_id': 'B', 'decision': 'exclude'}], 'original_counts': {'original_files': 3}}
        evidence = self.save('evidence', {'status': 'passed', 'qualification_scope': 'diagnostic_only'})
        for name in ('A', 'C'):
            actor_id = 'bvh/' + name
            receipt = self.save(name, {'actor_id': actor_id, 'model': self.model})
            self.catalog['actors'][actor_id] = {'actor_id': actor_id, 'model': self.model,
                'receipt': receipt, 'mapping': evidence, 'validation': evidence}
        native = self.save('native', {'actor_id': 'virtual/shared_fixture', 'model': self.model})
        self.inputs = {
            'legacy_registration': self.save('legacy', self.legacy),
            'bvh_catalog': self.save('catalog', self.catalog),
            'han_b3d_admission': self.save('han', {
                'optical_source_excluded': False, 'limit_m': .005, 'maximum_tail_fraction': .1,
                'actors': [{'actor_id': 'han/s001', 'decision': 'exclude', 'reason': 'widespread_fixed_geometry_difference'}],
                'original_files': 1, 'known_original_motion_families': 2, 'empty_source_unknown_motion_denominator': 0,
            }), 'baseline_actors': {method: native for method in methods},
        }

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, name, value):
        return write_new(self.root / (name + '.json'), value)

    def test_replaces_models_but_retains_all_source_and_baseline_obligations(self):
        result = reconcile(self.inputs)
        required = result['required_objects']
        self.assertIn('actor:bvh/C', required)  # New roster is not limited to old candidates.
        self.assertIn('actor:virtual/shared_fixture', required)
        self.assertEqual(len(required['actor:virtual/shared_fixture']['methods']), 8)
        self.assertEqual(required['gold:han_optical'], self.legacy['required_objects']['gold:han_optical'])
        self.assertIn('gold:han_native_osim', required)  # No whole-source silent exemption.
        for key in result['preserved_non_actor_obligations']:
            self.assertEqual(required[key], self.legacy['required_objects'][key])
        transitions = result['historical_transitions']
        self.assertEqual(transitions['actor:bvh/A/0123456789ab']['replacement'], 'actor:bvh/A')
        self.assertEqual(transitions['actor:bvh/B/abcdef012345']['status'], 'excluded_in_this_source')
        self.assertFalse(transitions['actor:han/s001/s001_split0']['excluded_in_other_sources'])
        self.assertFalse(result['A_passed'])
        self.assertEqual(checked_requirements(result), required)

    def test_gate_rebuild_rejects_deleted_failure_and_rewritten_history(self):
        result = reconcile(self.inputs)
        for key in ('gold:han_optical', 'baseline:motionlcm', 'actor:bvh/C'):
            bad = copy.deepcopy(result)
            del bad['required_objects'][key]
            with self.assertRaises(ValueError):
                checked_requirements(bad)
        bad = copy.deepcopy(result)
        bad['historical_transitions']['actor:han/s001/s001_split0']['historical_A_passed'] = True
        with self.assertRaises(ValueError):
            checked_requirements(bad)

    def test_source_exclusion_cannot_drop_an_admitted_body_or_another_baseline(self):
        bad_catalog = copy.deepcopy(self.catalog)
        del bad_catalog['actors']['bvh/C']
        bad = dict(self.inputs, bvh_catalog=self.save('missing_body', bad_catalog))
        with self.assertRaises(ValueError):
            reconcile(bad)
        bad = copy.deepcopy(self.inputs)
        del bad['baseline_actors']['omnicontrol']
        with self.assertRaises(ValueError):
            reconcile(bad)

    def test_source_assets_are_checked_again_and_unknown_history_is_not_dropped(self):
        result = reconcile(self.inputs)
        Path(self.model['path']).write_text('changed model')
        with self.assertRaises(ValueError):
            checked_requirements(result)
        other = copy.deepcopy(self.legacy)
        other['required_objects']['unrecognized:must_remain'] = {'status': 'failed'}
        bad = dict(self.inputs, legacy_registration=self.save('unknown_history', other))
        with self.assertRaises(ValueError):
            reconcile(bad)

    def concrete_registry(self):
        from motiogen.evalkit.alignment.object_registry import build_registry
        protocol=copy.deepcopy(self.legacy['protocol'])
        for source in protocol['gold_sources']:source['reference_class']='measurement'
        optical=self.save('optical_roster',{'actors':[{'actor_id':'han/s001','decision':'admit'}]})
        sources=[{'source':'collaborate_bvh','representation':'BVH','inventory':self.catalog['inputs']['admission'],
                  'rows_path':['actors'],'actor_prefix':'bvh/','observables':'declared frames'},
                 {'source':'han_native_osim','representation':'B3D','inventory':self.inputs['han_b3d_admission'],
                  'rows_path':['actors'],'observables':'none after exclusion'},
                 {'source':'han_optical','representation':'C3D','inventory':optical,
                  'rows_path':['actors'],'observables':'observed points'}]
        inputs={'previous_requirements':self.save('reconciled',reconcile(self.inputs)),
                'protocol':self.save('new_protocol',protocol),'sources':sources,'candidate_indexes':[]}
        return build_registry(inputs,self.root/'objects')

    def test_concrete_objects_preserve_source_exclusions_and_missing_models(self):
        result=self.concrete_registry();objects=checked_requirements(result)
        self.assertIn('actor:han/s001',objects)
        self.assertIsNone(objects['actor:han/s001']['model'])
        self.assertEqual(objects['actor:han/s001']['sources'],['han_optical'])
        self.assertIn('gold_map:han_optical:C3D:han/s001',objects)
        self.assertNotIn('gold_map:han_native_osim:B3D:han/s001',objects)
        self.assertTrue(all('acceptance_contract' in b for b in objects.values()))
        self.assertFalse(result['k2_0_allowed'])

    def test_concrete_registry_rejects_deleted_shoulder_check_or_changed_identity(self):
        result=self.concrete_registry()
        for key in ('gold_map:han_optical:C3D:han/s001','baseline:motionlcm','actor:han/s001'):
            bad=copy.deepcopy(result);del bad['required_objects'][key]
            with self.assertRaises(ValueError):checked_requirements(bad)
        bad=copy.deepcopy(result);bad['required_objects']['actor:han/s001']['model']=self.model
        with self.assertRaises(ValueError):checked_requirements(bad)
        key='gold_map:han_optical:C3D:han/s001';bad=copy.deepcopy(result)
        contract=json.loads(Path(bad['required_objects'][key]['acceptance_contract']['path']).read_text())
        del contract['checks']['complete_shoulder_observations']
        bad['required_objects'][key]['acceptance_contract']=self.save('shortened_contract',contract)
        with self.assertRaises(ValueError):checked_requirements(bad)

    def test_actor_feature_evidence_is_bound_without_granting_A(self):
        from motiogen.evalkit.alignment.object_registry import build_registry
        initial=self.concrete_registry();inputs=copy.deepcopy(initial['inputs']);actor='han/s001'
        native=self.save('native_feature_source',{'actor_id':actor})
        feature=self.save('feature_map',{'actor_id':actor,'model':self.model,'native_mapping':native})
        evidence_value={'actor_id':actor,'model':self.model,'mapping':feature,
                        'source_admission':{'decision':'admit'},'binding_checks_passed':True}
        evidence=self.save('feature_evidence',evidence_value)
        value={'actor_id':actor,'model':self.model,'mapping':native,'actor_feature_mapping':feature,
               'actor_feature_evidence':evidence,'actor_feature_binding_passed':True}
        ref=self.save('feature_candidate',value)
        inputs['candidate_indexes']=[self.save('feature_index',{'actors':[{'actor_id':actor,'result':ref}]})]
        result=build_registry(inputs,self.root/'feature_objects');objects=checked_requirements(result)
        self.assertEqual(objects['actor:'+actor]['actor_feature_mapping'],feature)
        self.assertFalse(result['A_passed'])
        for label,changed in [('actor',{'actor_id':'other'}),('excluded',{'source_admission':{'decision':'exclude'}}),
                              ('model',{'model':native}),('status',{'binding_checks_passed':False})]:
            wrong=self.save('feature_bad_evidence_'+label,{**evidence_value,**changed})
            candidate=self.save('feature_bad_candidate_'+label,{**value,'actor_feature_evidence':wrong})
            inputs['candidate_indexes']=[self.save('feature_bad_index_'+label,{'actors':[{'actor_id':actor,'result':candidate}]})]
            with self.assertRaises(ValueError):build_registry(inputs,self.root/('feature_bad_'+label))

    def test_source_mapping_is_bound_to_shared_actor_without_inheriting_excluded_source(self):
        from motiogen.evalkit.alignment.object_registry import build_registry
        initial=self.concrete_registry();inputs=copy.deepcopy(initial['inputs'])
        mapping=self.save('optical_map',{'actor_id':'han/s001'})
        candidate=self.save('optical_candidate',{'actor_id':'han/s001','model':self.model,
            'source_mappings':{'han_optical:C3D':mapping}})
        inputs['candidate_indexes']=[self.save('candidate_index',{'actors':[{'actor_id':'han/s001','result':candidate}]})]
        result=build_registry(inputs,self.root/'mapped_objects');objects=checked_requirements(result)
        actor=objects['actor:han/s001'];source=objects['gold_map:han_optical:C3D:han/s001']
        self.assertEqual(actor['model'],source['model']);self.assertEqual(source['mapping'],mapping)
        self.assertNotIn('gold_map:han_native_osim:B3D:han/s001',objects)
        self.assertFalse(result['A_passed'])
        wrong_map=self.save('wrong_source_actor',{'actor_id':'han/other'})
        bad=self.save('wrong_candidate',{'actor_id':'han/s001','model':self.model,
            'source_mappings':{'han_optical:C3D':wrong_map}})
        inputs['candidate_indexes']=[self.save('wrong_candidate_index',{'actors':[{'actor_id':'han/s001','result':bad}]})]
        with self.assertRaises(ValueError):build_registry(inputs,self.root/'bad_objects')
        alternate=self.root/'other_model.osim';alternate.write_text('another frozen model')
        wrong_map=self.save('wrong_source_model',{'actor_id':'han/s001','model':asset(alternate)})
        bad=self.save('wrong_model_candidate',{'actor_id':'han/s001','model':self.model,
            'source_mappings':{'han_optical:C3D':wrong_map}})
        inputs['candidate_indexes']=[self.save('wrong_model_index',{'actors':[{'actor_id':'han/s001','result':bad}]})]
        with self.assertRaises(ValueError):build_registry(inputs,self.root/'wrong_model_objects')


if __name__ == '__main__':
    unittest.main()
