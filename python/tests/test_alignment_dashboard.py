from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from motiogen.evalkit.alignment.artifacts import write_new
from motiogen.evalkit.alignment.dashboard import EvidenceReader, source_rows, motion_counts, progress_job


class DashboardTests(unittest.TestCase):
    def test_fresh_progress_is_read_but_changed_frozen_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = write_new(root/'progress.json', {'completed': 1})
            reader = EvidenceReader(root)
            self.assertEqual(reader.read(ref)[0]['completed'], 1)
            (root/'progress.json').write_text('{"completed": 20}')
            self.assertEqual(reader.read('progress.json')[0]['completed'], 20)
            with self.assertRaises(ValueError):
                reader.read(ref)
            with self.assertRaises(ValueError):
                reader.read('/etc/passwd')

    def test_source_exclusions_and_numeric_pass_do_not_grant_A(self):
        doc = {'admission': {'actors': [
            {'actor_id': 'A', 'decision': 'admit'}, {'actor_id': 'B', 'decision': 'exclude'}]},
            'mapping': {'actors': [{'actor_id': 'bvh/A', 'status': 'passed'}, {'actor_id': 'bvh/B', 'status': 'passed'}]}}
        rows = source_rows('bvh', doc)
        self.assertTrue(rows[0]['numeric_passed'])
        self.assertEqual(rows[0]['A_status'], 'not_certified')
        self.assertEqual(rows[1]['mapping'], 'excluded')
        self.assertIsNone(rows[1]['numeric_passed'])
        del doc['mapping']
        self.assertEqual(source_rows('bvh', doc)[0]['mapping'], 'pending')

    def test_articulated_metrics_reject_other_actor_model_or_modality(self):
        from copy import deepcopy
        from motiogen.evalkit.alignment.optical_articulated_view import published_card
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);reader=EvidenceReader(root)
            binding={'natural_actor_id':'andy/A','modality':'optical',
                'model':{'path':'actor.osim','sha256':'model'},'mapping':{'path':'mapping.json','sha256':'mapping'}}
            report={**binding,'pose_solver':'global_articulated_OSIM_IK','uses_IMU':False,'A_qualified':False,
                'whole_body':{'p95_m':.02},'whole_body_converged_only':{'p95_m':.019},
                'regions':{},'raw_point_distance_variation':{}}
            ref=write_new(root/'report.json',report)
            value=published_card(reader,ref,binding)
            self.assertTrue(value['publication_verified']);self.assertNotIn('A_status',value)
            for key,new in [('natural_actor_id','andy/B'),('modality','imu'),('model',{'sha256':'other'}),('mapping',None)]:
                changed=deepcopy(binding);changed[key]=new
                with self.assertRaises(ValueError):published_card(reader,ref,changed)

    def test_decoding_and_partial_clusters_are_not_full_body_mappings(self):
        doc = {'mapping': {'rows': [{'actor_id': 'N', 'id': 'n1', 'entire_head_constant': True, 'entire_sacrum_constant': False}]}}
        row = source_rows('neck', doc)[0]
        self.assertEqual(row['mapping'], 'decoded')
        self.assertIsNone(row['numeric_passed'])
        self.assertTrue(row['issues'])
        row = source_rows('xsens', {'admission': {'actors': [{'actor_id': 'X', 'decision': 'admit'}]}})[0]
        self.assertEqual(row['mapping'], 'clusters')
        self.assertEqual(row['A_status'], 'not_certified')

    def test_optical_review_does_not_reuse_old_mapping_or_report_excluded_records(self):
        doc={'admission':{'actors':[{'actor_id':'andy/0','decision':'retained_pending_admission','original_records':15}]},
             'mapping':{'actors':[{'actor_id':'andy/0','calibration':{}}]}}
        row=source_rows('andy_optical',doc)[0]
        self.assertEqual(row['mapping'],'pending')
        self.assertEqual(row['motions'],{'original':15,'kept':0,'excluded':0,'pending':15})
        self.assertIsNone(row['numeric_passed'])

    def test_actor_admission_keeps_motion_exclusions_and_does_not_grant_mapping(self):
        d={'mapping':{'actors':[{'actor_id':'han/a','calibration':{}}]},
           'admission':{'actors':[{'actor_id':'han/a','decision':'admit','original_records':10,'accepted_records':9}]}}
        a=source_rows('optical',d)[0]
        self.assertEqual(a['admission'],'admit');self.assertEqual(a['motions'],{'original':10,'kept':9,'excluded':1})
        self.assertIsNone(a['numeric_passed']);self.assertEqual(a['A_status'],'not_certified')
        self.assertEqual(motion_counts({'decision':'exclude','known_original_motion_families':20}),{'original':20,'kept':0,'excluded':20})

    def test_same_actor_keeps_distinct_source_admission_and_job_does_not_promote_it(self):
        optical = {'admission': {'actors': [{'actor_id': 'andy/2193', 'decision': 'exclude',
                    'original_records': 15, 'accepted_records': 0}]}}
        inertial = {'admission': {'actors': [{'actor_id': 'andy/2193', 'decision': 'admit',
                    'original_records': 15, 'accepted_records': 15}]}}
        self.assertEqual(source_rows('andy_optical', optical)[0]['admission'], 'exclude')
        self.assertEqual(source_rows('xsens', inertial)[0]['admission'], 'admit')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);ref=write_new(root/'progress.json', {'title':'old', 'completed': 7, 'total': 13, 'A_qualified': False})
            job=progress_job(EvidenceReader(root), {'path': ref, 'source_label': 'Andy Xsens C3D',
                'phase_label': '映射子检查', 'population_label': '原始目录 13 人，不是准入人数',
                'admission_effect': '不修改准入', 'title': 'clear'})
            self.assertEqual(job['title'], 'clear')
            self.assertFalse(job['A_qualified'])
            self.assertEqual(job['completed'], 7)
            self.assertEqual(job['population_label'], '原始目录 13 人，不是准入人数')
            self.assertEqual(EvidenceReader(root).read(ref)[0]['title'], 'old')


if __name__ == '__main__':
    unittest.main()
