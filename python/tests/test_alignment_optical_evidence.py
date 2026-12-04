from pathlib import Path
import sys
import unittest
from copy import deepcopy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.optical_evidence import observation_rows


class OpticalEvidence(unittest.TestCase):
    def test_coverage_roles_and_source_identity_cannot_change(self):
        r={'actors':[{'actor_id':'a','calibration':[{'path':'one','sha256':'1'}],
                      'validation':[{'path':'two','sha256':'2'}]}]}
        rows=[{'actor_id':'a','role':role,'source':s} for role in ('calibration','validation') for s in r['actors'][0][role]]
        self.assertEqual(len(observation_rows(r,{'rows':rows})),2)
        bad=[rows[:1],rows+rows[:1]]
        for field,value in [('actor_id','b'),('role','calibration'),('source',{'path':'two','sha256':'wrong'})]:
            changed=deepcopy(rows);changed[-1][field]=value;bad.append(changed)
        for values in bad:
            with self.assertRaises(ValueError):observation_rows(r,{'rows':values})
        r['actors'][0]['validation']=r['actors'][0]['calibration']
        with self.assertRaises(ValueError):observation_rows(r,{'rows':rows})


if __name__=='__main__':unittest.main()
