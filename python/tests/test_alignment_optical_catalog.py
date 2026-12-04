from pathlib import Path
import json
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.artifacts import asset
from motiogen.evalkit.alignment.optical_catalog import OpticalSourceAdmission,FileOpticalSourceAdmission
from motiogen.evalkit.alignment.source_catalog import ExcludedSource


class OpticalCatalog(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        archive=self.root/'source.zip';archive.write_bytes(b'original source')
        def save(name,data):
            p=self.root/name;p.write_text(json.dumps(data));return asset(p)
        registration=save('registration.json',{'archive':asset(archive)})
        rows=[dict(member=n,sha256=n,actor_id=a,decision=d,source_quality_passed=True,reason='source_policy')
              for n,a,d in [('keep','andy/a','admit'),('tail','andy/a','exclude'),('actor','andy/b','exclude')]]
        admission=save('admission.json',{'registration':registration,'archive':asset(archive),'records':rows,
                      'actors':[dict(actor_id='andy/a',decision='admit'),dict(actor_id='andy/b',decision='exclude')]})
        self.pointer=save('pointer.json',{'schema':'active-optical-source-admission-v1','admission':admission,'registration':registration})
        self.catalog=OpticalSourceAdmission(self.pointer['path'])

    def tearDown(self):self.temp.cleanup()

    def test_source_identity_actor_and_exclusions(self):
        row=self.catalog.resolve_for_alignment('keep','keep',actor_id='andy/a');row['decision']='exclude'
        self.assertEqual(self.catalog.resolve_for_alignment('keep','keep',actor_id='andy/a')['decision'],'admit')
        for name,actor in [('tail','andy/a'),('actor','andy/b')]:
            with self.assertRaises(ExcludedSource):self.catalog.resolve_for_alignment(name,name,actor_id=actor)
        for member,digest,actor in [('keep','changed','andy/a'),('keep','keep','andy/b'),('new','new','andy/a')]:
            with self.assertRaises(ValueError):self.catalog.resolve_for_alignment(member,digest,actor_id=actor)
        with self.assertRaises(ValueError):self.catalog.require_K_qualification()

    def test_ledger_mutation_is_not_hidden_by_cached_rows(self):
        (self.root/'admission.json').write_text('{}')
        with self.assertRaises(ValueError):self.catalog.resolve_for_alignment('keep','keep',actor_id='andy/a')


class FileOpticalCatalog(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        def save(name,data):
            p=self.root/name;p.write_text(json.dumps(data));return asset(p)
        self.save=save;self.sources=[]
        for name in ('kept.c3d','tail.c3d'):
            path=self.root/name;path.write_bytes(name.encode());self.sources.append(asset(path))
        original=save('original.json',{'actors':[{'actor_id':'han/a','calibration':[self.sources[0]],'validation':[self.sources[1]]}]})
        registration=save('registration.json',{'original_registration':original})
        self.rows=[dict(source_id=s['path'],sha256=s['sha256'],actor_id='han/a',decision=d,
                        source_quality_passed=d=='admit',reason='source_correspondence_defect')
                   for s,d in zip(self.sources,('admit','exclude'))]
        self.document={'registration':registration,'records':self.rows,'actors':[{'actor_id':'han/a','decision':'admit'}]}
        admission=save('admission.json',self.document)
        self.pointer=save('pointer.json',{'schema':'active-file-optical-source-admission-v1','admission':admission,'registration':registration})
        self.catalog=FileOpticalSourceAdmission(self.pointer['path'])

    def tearDown(self):self.temp.cleanup()

    def test_direct_file_tail_actor_identity_and_changed_raw_are_enforced(self):
        keep,tail=self.sources
        self.assertEqual(self.catalog.resolve_for_alignment(keep['path'],keep['sha256'],actor_id='han/a')['decision'],'admit')
        with self.assertRaises(ExcludedSource):self.catalog.resolve_for_alignment(tail['path'],tail['sha256'],actor_id='han/a')
        with self.assertRaises(ValueError):self.catalog.resolve_for_alignment(keep['path'],keep['sha256'],actor_id='han/b')
        Path(keep['path']).write_bytes(b'mutated')
        with self.assertRaises(ValueError):self.catalog.resolve_for_alignment(keep['path'],keep['sha256'],actor_id='han/a')
        with self.assertRaises(ValueError):self.catalog.require_K_qualification()

    def test_removing_failed_original_record_cannot_satisfy_source_roster(self):
        self.document['records']=self.rows[:1]
        admission=self.save('shortened.json',self.document)
        pointer=json.loads(Path(self.pointer['path']).read_text());pointer['admission']=admission
        path=self.save('short_pointer.json',pointer)
        with self.assertRaises(ValueError):FileOpticalSourceAdmission(path['path'])


if __name__=='__main__':unittest.main()
