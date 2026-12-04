import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.artifacts import asset, write_new
from motiogen.evalkit.alignment.round_gate import round_qualification_gate


class RoundGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.scope=json.loads((Path(__file__).resolve().parents[2]/'config/evalkit_osim_alignment_v1/round_scope_v1.json').read_text())

    def tearDown(self):self.tmp.cleanup()

    def accepted(self, label, **identity):
        contract=write_new(self.root/(label+'_contract.json'),{'schema':'osim-alignment-acceptance-contract-v1',
            'checks':{'cross_pose':{'reference_class':'deterministic','reference_origins':['known_state']}},'grants':['declared_point_mapping']})
        binding={'acceptance_contract':contract,**identity}
        evidence=write_new(self.root/(label+'_evidence.json'),{'qualification_claims':{'cross_pose':{
            'status':'passed','qualification':'A_check','k_fit_used':False,'independent_reference':True,
            'reference_class':'deterministic','reference_origin':'known_state','binding':binding}}})
        receipt={'schema':'osim-alignment-certificate-v1','binding':binding,'status':'passed',
            'independent_validation':True,'qualification_scope':'complete_A_object','k_fit_used':False,
            'grants':['declared_point_mapping'],'checks':{'cross_pose':{'asset':evidence,'claim_id':'cross_pose'}}}
        return binding,receipt

    def test_only_all_other_real_certificates_allow_pass_with_todo(self):
        binding,receipt=self.accepted('bvh',source='collaborate_bvh')
        required={'gold:bvh':binding,'gold:orthoload':{'source':'orthoload'},'actor_catalog:orthoload':{'source':'orthoload'}}
        scope=write_new(self.root/'scope.json',self.scope)
        failed=round_qualification_gate(required,{},scope)
        self.assertFalse(failed['A_round_passed'])
        result=round_qualification_gate(required,{'gold:bvh':receipt},scope)
        self.assertEqual(result['status'],'passed_with_todo')
        self.assertFalse(result['A_full_program_passed'])
        self.assertEqual(result['full_program_required_count'],3)
        self.assertTrue(all(v['grants']==[] and not v['downstream_use_allowed'] for v in result['deferred_objects'].values()))
        tampered=copy.deepcopy(receipt);tampered['qualification_scope']='numerical_diagnostic'
        self.assertFalse(round_qualification_gate(required,{'gold:bvh':tampered},scope)['k2_0_allowed'])

    def test_cannot_defer_another_source_or_hide_a_failed_baseline(self):
        binding,receipt=self.accepted('bvh',source='collaborate_bvh')
        required={'gold:bvh':binding,'gold:orthoload':{'source':'orthoload'},'baseline:motionlcm':{'method':'motionlcm'}}
        scope=write_new(self.root/'scope.json',self.scope)
        self.assertFalse(round_qualification_gate(required,{'gold:bvh':receipt},scope)['A_round_passed'])
        changed=copy.deepcopy(self.scope);changed['deferred_gold_sources']['han_optical']=changed['deferred_gold_sources']['orthoload']
        bad=write_new(self.root/'bad_scope.json',changed)
        with self.assertRaises(ValueError):round_qualification_gate(required,{},bad)

    def excluded_han(self):
        admission = {'actors': [{'actor_id': 'han/s001', 'decision': 'exclude'}],
            'optical_source_excluded': False, 'limit_m': .005, 'maximum_tail_fraction': .1,
            'original_files': 33, 'known_original_motion_families': 178,
            'empty_source_unknown_motion_denominator': 5}
        policy = {'authority': 'explicit_user_instruction', 'disposition': 'excluded_all_actors',
            'scope': 'B3D_source_only', 'mapping_qualified': False, 'downstream_use_allowed': False,
            'grants': [], 'is_todo': False, 'actor_roster': ['han/s001'],
            'admission': write_new(self.root/'admission.json', admission)}
        scope = copy.deepcopy(self.scope)
        scope['approved_source_exclusions'] = {'han_native_osim': policy}
        required = {prefix+source: {'source': source}
            for source in ('han_native_osim', 'orthoload') for prefix in ('gold:', 'actor_catalog:')}
        return admission, policy, scope, required

    def test_source_exclusion_resolves_accounting_without_grants_or_optical_exemption(self):
        _, _, scope, required = self.excluded_han()
        bvh, bvh_certificate = self.accepted('bvh', source='collaborate_bvh')
        optical, optical_certificate = self.accepted('optical', source='han_optical')
        required.update({'gold:bvh': bvh, 'gold:han_optical': optical})
        scope_ref = write_new(self.root/'scope.json', scope)
        result = round_qualification_gate(required, {'gold:bvh': bvh_certificate}, scope_ref)
        self.assertFalse(result['k2_0_allowed'])
        self.assertEqual(result['current_round_gate']['rows']['gold:han_optical'], 'missing')
        self.assertEqual(result['full_program_required_count'], 6)
        self.assertEqual(result['source_disposition_count'], 2)
        disposed = result['source_dispositions']['han_native_osim']
        self.assertEqual(disposed['original_denominator']['known_original_motion_families'], 178)
        self.assertTrue(disposed['accounting_complete'])
        self.assertFalse(disposed['mapping_qualified'])
        self.assertFalse(disposed['is_todo'])
        self.assertFalse(disposed['downstream_use_allowed'])
        self.assertEqual(disposed['grants'], [])
        self.assertEqual(set(result['deferred_objects']), {'gold:orthoload', 'actor_catalog:orthoload'})
        result = round_qualification_gate(required, {'gold:bvh': bvh_certificate,
            'gold:han_optical': optical_certificate}, scope_ref)
        self.assertEqual(result['status'], 'passed_with_todo')
        self.assertEqual(result['forbidden_downstream_sources'], ['han_native_osim', 'orthoload'])
        self.assertFalse(result['A_full_program_passed'])

    def test_exclusion_cannot_hide_retained_actors_other_sources_or_incomplete_roster(self):
        admission, policy, scope, required = self.excluded_han()
        required['gold:andy'] = {'source': 'andy_optical'}
        for index, change in enumerate(({'actor_roster': []}, {'grants': ['SE3']},
                {'is_todo': True}, {'scope': 'all_Han'}, {'downstream_use_allowed': True})):
            altered = copy.deepcopy(scope)
            altered['approved_source_exclusions']['han_native_osim'].update(change)
            with self.assertRaises(ValueError):
                round_qualification_gate(required, {}, write_new(self.root/f'policy_{index}.json', altered))
        for index, change in enumerate(({'actors': [{'actor_id': 'han/s001', 'decision': 'admit'}]},
                {'optical_source_excluded': True}, {'limit_m': .006}, {'actors': []})):
            altered = copy.deepcopy(scope)
            altered['approved_source_exclusions']['han_native_osim']['admission'] = write_new(
                self.root/f'ledger_{index}.json', {**admission, **change})
            with self.assertRaises(ValueError):
                round_qualification_gate(required, {}, write_new(self.root/f'scope_{index}.json', altered))
        scope_ref = write_new(self.root/'scope.json', scope)
        for extra in ({'actor:han/s001': {'source': 'han_native_osim', 'sources': ['han_native_osim', 'han_optical']}},
                {'baseline:test': {'source': 'han_native_osim', 'method': 'test'}}):
            with self.assertRaises(ValueError):round_qualification_gate({**required, **extra}, {}, scope_ref)
        Path(policy['admission']['path']).write_text('{}')
        with self.assertRaises(ValueError):round_qualification_gate(required, {}, scope_ref)


if __name__=='__main__':unittest.main()
