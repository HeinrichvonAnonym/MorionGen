from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,write_new,qualification_gate
from motiogen.evalkit.alignment.certificates import certificate_issues


class Certificates(unittest.TestCase):
    def setUp(self):
        scratch=ROOT/'develop_logs/test_runs/20261125_osim_A_gate/test_scratch'
        scratch.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=scratch);self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.contract={'schema':'osim-alignment-acceptance-contract-v1','grants':['point.position'],
            'checks':{name:{'reference_class':'deterministic','reference_origins':['known_state']} for name in ['geometry','cross_pose']}}
        contract=write_new(self.root/'contract.json',self.contract)
        self.binding={'actor_id':'virtual/a','model':'frozen-model-digest','acceptance_contract':contract}
        claims={name:{'status':'passed','qualification':'A_check','reference_class':'deterministic',
            'reference_origin':'known_state','k_fit_used':False,'independent_reference':True,'binding':self.binding}
            for name in self.contract['checks']}
        self.document={'qualification_claims':claims}
        self.evidence=write_new(self.root/'evidence.json',self.document)
        self.receipt={'schema':'osim-alignment-certificate-v1','binding':self.binding,
            'status':'passed','independent_validation':True,'qualification_scope':'complete_A_object','k_fit_used':False,
            'grants':['point.position'],'checks':{name:{'asset':self.evidence,'claim_id':name} for name in claims}}

    def test_all_frozen_requirements_must_have_bound_evidence(self):
        self.assertEqual(certificate_issues(self.binding,self.receipt),[])
        self.assertTrue(qualification_gate({'object':self.binding},{'object':self.receipt})['passed'])

    def test_plain_passed_experiment_is_not_a_certificate(self):
        self.assertTrue(certificate_issues(self.binding,{'status':'passed','independent_validation':True}))
        row={'binding':self.binding,'status':'passed','independent_validation':True}
        self.assertFalse(qualification_gate({'object':self.binding},{'object':row})['k2_0_allowed'])

    def test_dropping_failed_requirement_cannot_shrink_acceptance(self):
        del self.receipt['checks']['geometry']
        self.assertIn('mandatory_check_set_changed',certificate_issues(self.binding,self.receipt))

    def test_positions_cannot_inherit_full_SE3(self):
        self.receipt['grants'].append('segment.SE3')
        self.assertIn('observable_scope_changed',certificate_issues(self.binding,self.receipt))

    def test_edited_evidence_does_not_reuse_old_certificate(self):
        Path(self.evidence['path']).write_text('{}')
        self.assertTrue(any('evidence_identity' in s for s in certificate_issues(self.binding,self.receipt)))

    def test_engineering_or_K_reference_cannot_qualify(self):
        for change in [{'qualification':'engineering_check'}, {'reference_origin':'K_fit'},
                       {'k_fit_used':True}, {'independent_reference':False}]:
            document=deepcopy(self.document);document['qualification_claims']['geometry'].update(change)
            ref=write_new(self.root/('evidence_'+str(len(list(self.root.iterdir())))+'.json'),document)
            receipt=deepcopy(self.receipt);receipt['checks']['geometry']['asset']=ref
            self.assertTrue(certificate_issues(self.binding,receipt),change)

    def test_actor_binding_inside_evidence_must_match(self):
        document=deepcopy(self.document);document['qualification_claims']['geometry']['binding']['actor_id']='virtual/b'
        ref=write_new(self.root/'wrong_actor.json',document)
        self.receipt['checks']['geometry']['asset']=ref
        self.assertIn('geometry:binding_changed',certificate_issues(self.binding,self.receipt))

    def test_pending_or_changed_model_and_mapping_assets_cannot_be_certified(self):
        contract=deepcopy(self.contract);contract['required_binding_assets']=['model','mapping']
        binding={**self.binding,'model':None,'mapping':None,
                 'acceptance_contract':write_new(self.root/'concrete_contract.json',contract)}
        issues=certificate_issues(binding,{**self.receipt,'binding':binding})
        self.assertIn('model:missing_or_changed_binding_asset',issues)
        self.assertIn('mapping:missing_or_changed_binding_asset',issues)


if __name__=='__main__':unittest.main()
