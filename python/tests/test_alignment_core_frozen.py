"""Actual frozen-asset equivalence. Run under the registered OpenSim Python."""
import os
import time
from pathlib import Path
import pytest
from alignment_core_fixtures import (OUT,register,doc,read,write_new,verify_asset,
    check_andy,check_bvh,screen_existing_roster,check_source_mask_replay)


@pytest.fixture(scope='module')
def run():
    path=Path(os.environ['ALIGNMENT_CORE_RUN_DIR']).resolve()
    assert path.is_relative_to(OUT) and not path.exists()
    path.mkdir(parents=True)
    frozen=doc(OUT/'frozen_inputs.json');started=time.monotonic()
    for ref in frozen['assets']:verify_asset(ref)
    registration=register(path)
    result={'path':path,'registration':registration,'actors':[]}
    yield result
    for ref in frozen['assets']:verify_asset(ref)
    for ref in read(registration)['implementation']:verify_asset(ref)
    write_new(path/'summary.json',{'registration':registration,'actors':result['actors'],
        'prescreen':result.get('prescreen'),'frozen_sets':frozen['sets'],'unique_frozen_assets':len(frozen['assets']),
        'all_frozen_assets_unchanged':True,'implementation_unchanged_during_run':True,
        'elapsed_s':time.monotonic()-started,'A_qualified':False,'k2_0_allowed':False})


@pytest.mark.parametrize('actor',['andy/2274','andy/5124','andy/5319'])
def test_frozen_optical_dual_scopes_probes_readback_masks_and_scoped_gate(run,actor):
    row=check_andy(actor,run['path'],run['registration']);run['actors'].append(row)
    assert row['passed']==(actor!='andy/5124')
    if actor=='andy/5319':
        e=read(row['evaluation']);assert e['quarantined_motions']==['S2T2']
        assert e['scopes']['retained_all']['motions']==14
        assert e['scopes']['retained_noncalibration']['motions']==12


def test_frozen_bvh_probes_readback_and_scoped_gate(run):
    row=check_bvh(run['path'],run['registration']);run['actors'].append(row)
    assert row['passed']


def test_raw_prescreen_reproduces_layout_changes_and_pelvis_reversal_without_IK(run):
    ref=screen_existing_roster(run['path']);run['prescreen']=ref;r=read(ref);a=r['actors']
    assert len(a)==13 and len(r['records'])==195
    assert sum(m['frames'] for v in a.values() for m in v['motions'])==2621445
    # These are checks of previously documented evidence, not new admission cutoffs.
    assert a['andy/2193']['groups']['RThigh']['pair_spans']['RTHI/RKNE']['span_m']>.17
    assert a['andy/8524']['groups']['LThigh']['pair_spans']['LTHI/LKNE']['span_m']>.21
    assert a['andy/8524']['groups']['LThigh']['calibration_pairwise_RMS_m'][0]['rms_m']>.21
    assert len({m['metadata']['date'] for m in a['andy/909']['motions']})==2
    assert a['andy/909']['groups']['LThigh']['pair_spans']['LTHI/LKNE']['span_m']>.025
    m=next(m for m in a['andy/5319']['motions'] if m['motion']=='S2T2')
    assert m['bilateral']['posterior_vs_anterior']['valid_frames']==8760
    assert m['bilateral']['posterior_vs_anterior']['negative_frames']==8760
    assert all(m['bilateral']['posterior_vs_anterior']['negative_frames']==0 for m in a['andy/5319']['motions'] if m['motion']!='S2T2')
    assert not r['optimizer_called'] and not r['automatic_disposition']


@pytest.mark.parametrize('actor,motion',[('andy/2274','S1T2'),('andy/5124','S4T4'),('andy/5319','S2T2')])
def test_original_source_mask_and_repair_replay_without_solver(run,actor,motion):
    ref=check_source_mask_replay(actor,motion,run['path'])
    assert read(ref)['mask_exactly_equal'] and read(ref)['repair_exactly_equal']
