import json
from pathlib import Path
from motiogen.evalkit.alignment.closure_distributions import tagged_regions

ROOT=Path(__file__).resolve().parents[2]


def test_preregistered_layout_strata_do_not_expand_to_whole_actor():
    cfg=json.loads((ROOT/'config/evalkit_osim_alignment_v1/andy_full_roster_v2.json').read_text())
    base=json.loads((ROOT/cfg['base_config']).read_text());b=base['names'];rules=cfg['known_layout_anomalies']
    assert tagged_regions('andy/2274','S1T1',rules,b)=={'Head'}
    assert tagged_regions('andy/5319','S2T2',rules,b)=={'Pelvis'}
    assert tagged_regions('andy/5319','S2T1',rules,b)==set()
    assert tagged_regions('andy/8524','S6T3',rules,b)=={'LFoot'}
    assert tagged_regions('andy/3327','S3T1',rules,b)=={'LForearm'}
    assert tagged_regions('andy/909','S1T1',rules,b)==set(b)
    assert tagged_regions('andy/2193','S3T1',rules,b)==set()
