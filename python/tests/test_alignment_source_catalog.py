from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import write_new,asset
from motiogen.evalkit.alignment.source_catalog import SourceCatalog,ExcludedSource,assemble


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'develop_logs/test_runs');self.folder=Path(self.tmp.name)
        def save(name,value):return write_new(self.folder/name,value)
        self.save=save
        self.actor='bvh/LAB/S2';self.model=save('model.json',{'fake_model_for_binding_tests':True})
        records=[{'actor_id':'LAB/S2','package':'LAB','member':name,'sha256':name,'decision':decision}
                 for name,decision in [('cal1','admit'),('cal2','admit'),('val1','admit'),('val2','admit'),('bad','exclude')]]
        records[-1]['reason']='different_fixed_geometry_or_topology'
        self.admission=save('admission.json',{'actors':[{'actor_id':'LAB/S2','decision':'admit'}],
            'records':records,'counts':{'original_files':5,'admit_files':4,'exclude_files':1}})
        self.registration=save('reg.json',{'admission':self.admission})
        self.receipt=save('receipt.json',{'actor_id':self.actor,'model':self.model,'geometry':{'names':['Hips','Head']}})
        self.mapping=save('mapping.json',{'actor_id':self.actor,'model':self.model,'nodes':['Hips','Head'],'calibration':records[:2]})
        self.evidence={'actor_id':self.actor,'model':self.model,'mapping':self.mapping,'status':'passed',
            'k_fit_used':False,'independent_reference':True,'source_mapping_fixed':True,
            'recordings':[dict(r,status='passed',fixed_geometry_passed=True) for r in records[2:4]]}
        evidence=save('result.json',self.evidence)
        self.models=save('models.json',{'registration':self.registration,'actors':[{'actor_id':self.actor,
            'model':self.model,'mapping':self.mapping,'receipt':self.receipt}]})
        self.validation={'registration':self.registration,'models':self.models,'actors':[{'actor_id':self.actor,'result':evidence,'status':'passed'}]}
        self.valid_ref=save('validation.json',self.validation)

    def tearDown(self):self.tmp.cleanup()

    def test_identity_exclusion_and_no_K_promotion(self):
        doc=assemble(self.admission['path'],self.models['path'],self.valid_ref['path'])
        ref=self.save('catalog.json',doc);catalog=SourceCatalog(ref['path'])
        self.assertEqual(catalog.resolve_for_alignment('LAB','val1','val1',actor_id=self.actor)['model'],self.model)
        binding=catalog.resolve_for_alignment('LAB','val1','val1',actor_id=self.actor)
        binding['model']['path']='caller_changed_returned_binding'
        self.assertEqual(catalog.resolve_for_alignment('LAB','val1','val1',actor_id=self.actor)['model'],self.model)
        with self.assertRaises(ExcludedSource):catalog.resolve_for_alignment('LAB','bad','bad',actor_id=self.actor)
        with self.assertRaises(ValueError):catalog.resolve_for_alignment('LAB','val1','val1',actor_id='bvh/LAB/S3')
        with self.assertRaises(ValueError):catalog.resolve_for_alignment('LAB','val1','tampered',actor_id=self.actor)
        with self.assertRaises(ValueError):catalog.resolve_for_alignment('LAB','unknown','unknown',actor_id=self.actor)
        with self.assertRaises(ValueError):catalog.require_K_qualification()
        Path(self.model['path']).write_text('changed')
        with self.assertRaises(ValueError):catalog.resolve_for_alignment('LAB','val1','val1',actor_id=self.actor)

    def test_missing_or_failed_validation_cannot_be_hidden_by_index(self):
        for tag in ('missing','failed','wrong_actor','K_reference'):
            e=deepcopy(self.evidence)
            if tag=='missing':e['recordings'].pop()
            elif tag=='failed':e['recordings'][0]['status']='failed'
            elif tag=='wrong_actor':e['actor_id']='bvh/LAB/S3'
            else:e['k_fit_used']=True
            ref=self.save(tag+'.json',e);v=deepcopy(self.validation);v['actors'][0]['result']=ref
            vr=self.save(tag+'_index.json',v)
            with self.assertRaises(ValueError):assemble(self.admission['path'],self.models['path'],vr['path'])


if __name__=='__main__':unittest.main()
