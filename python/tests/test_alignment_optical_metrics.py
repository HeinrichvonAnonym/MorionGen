from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.optical_metrics import summarize_actor


class OpticalMetricsTests(unittest.TestCase):
    def test_missing_samples_do_not_become_zero_error_and_support_is_excluded(self):
        unavailable={'used_for_placement':False,'valid':0,'total':10,'median_error_m':None,'maximum_error_m':None}
        observed=dict(unavailable,valid=5,median_error_m=.002,maximum_error_m=.1)
        support=dict(observed,used_for_placement=True,maximum_error_m=999)
        row={'actor_id':'a','validation':[{'clusters':{'head':{'markers':[unavailable,observed,support]}}}]}
        r=summarize_actor(row);c=r['clusters']['head']
        self.assertEqual((c['valid_samples'],c['total_samples']),(5,20))
        self.assertEqual(c['maximum_m'],.1);self.assertFalse(r['A_qualified'])
        row['validation'][0]['clusters']['head']['markers']=[unavailable]
        self.assertIsNone(summarize_actor(row)['clusters']['head']['maximum_m'])

    def test_record_medians_are_not_averaged(self):
        rows=[{'clusters':{'head':{'markers':[{'used_for_placement':False,'valid':100,'total':100,'median_error_m':m,'maximum_error_m':.1}]}}} for m in (.001,.05)]
        r=summarize_actor({'actor_id':'a','validation':rows})
        self.assertEqual(r['clusters']['head']['worst_record_marker_median_m'],.05)


if __name__=='__main__': unittest.main()
