"""Actual eight-source evidence, plus missing-channel and forged-scope controls."""
import copy
import os
from pathlib import Path
import numpy as np
import pytest

from motiogen.evalkit.alignment.core import certification as cert, canonical_features as features
from motiogen.evalkit.alignment.core._io import asset, read, write_new

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(os.environ.get('K2_HANDOFF_VALIDATION', str(ROOT/'develop_logs/test_runs/20261127_a_to_k_contract_and_baselines/validation_v4')))
INDEX = read(asset(RUN/'baselines/index.json'))


@pytest.mark.parametrize('row', INDEX['methods'], ids=lambda r: r['method'])
def test_all_eight_real_bindings_and_analytical_probes(row):
    assert row['passed']
    c = cert.validate_representation_certificate(row['certificate'])
    out = Path(row['evaluation']['path']).parent
    probes = read(asset(out/'formula_probes.json'))
    assert probes['case_count'] >= 50
    assert probes['formula_max_error_deg'] <= 1e-8
    assert probes['world_invariance_max_deg'] <= 1e-8
    assert any(any(v < 0 for v in case['expected_deg']) for case in probes['cases'])
    obs = read(c['binding']['observability'])
    assert len(obs['bodies']) == 15
    assert all(len(b['dofs']) == 6 for b in obs['bodies'].values())
    assert not obs['missing_is_zero'] and not c['full_SE3_qualified']
    assert obs['features']['head_thorax']['approved_range'] is None
    for side in ('l', 'r'):
        assert obs['features']['elbow_'+side]['approved_range'] is None
        assert obs['features']['wrist_'+side]['approved_range'] is None
    replay = read(asset(out/'native_replay.json'))
    assert replay['passed']
    if row['method'] not in ('motionlcm', 'omnicontrol'):
        expected = 'float32' if row['method'] in ('chois', 'closd') else 'float64'
        assert all(r['dtype'] == expected for r in replay['checks'])


def test_dart_discloses_both_channels_without_frame_identity_promotion():
    row = next(r for r in INDEX['methods'] if r['method'] == 'dart')
    c = cert.validate_representation_certificate(row['certificate'])
    d = c['disclosures']
    assert d['DART_dual_channel'] and not d['point_channel_replaced_by_FK']
    assert d['separate_point_channel_max_m'] == pytest.approx(.039528699276732845, abs=1e-12)


@pytest.mark.parametrize('method,count', [('motionlcm', 16), ('omnicontrol', 1)])
def test_humanml_native_positions_and_codec_rotations_are_distinct(method, count):
    row = next(r for r in INDEX['methods'] if r['method'] == method)
    c = cert.validate_representation_certificate(row['certificate']); o = read(c['binding']['observability'])
    replay = read(asset(Path(row['evaluation']['path']).parent/'native_replay.json'))
    assert replay['actual_records'] == count and not replay['RIC_replaced_by_rotation_FK']
    assert all(not r['channels_merged'] for r in replay['rows'])
    assert all(v['dofs']['ry'] == 'unobservable' for v in o['bodies'].values())
    assert o['features']['wrist_l']['components'] == ['unobservable']*2
    assert 'codec' in c['ROM_binding_scope']
    assert replay['rotation_reference']['native_method_has_rotation_fk_consumer'] is (method == 'omnicontrol')


def test_missing_and_singular_dofs_never_score_as_zero():
    obs = {'features': {'x': {'components': ['observable', 'unobservable', 'derived_convention']},
                        'absent': {'components': ['unobservable']}}}
    result = features.masked_features({'x': np.array([[0., 10., 20.], [np.nan, 10., 20.]])}, obs)
    np.testing.assert_array_equal(result['x']['valid'], [[True, False, False], [False, False, False]])
    assert np.isnan(result['x']['values'][0, 1:]).all() and result['absent']['values'] is None
    obs['features']['absent']['components'] = ['observable']
    with pytest.raises(ValueError, match='Promised feature absent'):
        features.masked_features({'x': np.zeros((1, 3))}, obs)


@pytest.mark.parametrize('field', ['scope', 'grants', 'full_SE3_qualified', 'force_eligible', 'disclosures'])
def test_certificate_scope_tampering_is_rejected_even_with_new_file_hash(tmp_path, field):
    original = read(INDEX['methods'][0]['certificate']); c = copy.deepcopy(original)
    if field in ('full_SE3_qualified', 'force_eligible'):
        c[field] = True
    elif field == 'grants':
        c[field].append('anatomical_truth')
    else:
        c[field] = 'forged'
    ref = write_new(tmp_path/'forged.json', c)
    with pytest.raises(ValueError):
        cert.validate_representation_certificate(ref)


@pytest.mark.parametrize('check', ['content_identity', 'source_native_fk', 'public_formula_probes',
                                 'explicit_observability', 'approved_ROM_binding'])
def test_each_mandatory_check_needs_evidence_and_failures_keep_the_denominator(tmp_path, check):
    original = read(INDEX['methods'][0]['evaluation'])
    missing = copy.deepcopy(original); missing['check_evidence'][check] = []
    with pytest.raises(ValueError, match='requires explicit evidence'):
        cert.issue_representation(tmp_path/'missing', original['binding'], missing)
    failed = copy.deepcopy(original); failed['checks'][check] = False
    row = cert.issue_representation(tmp_path/'failed', original['binding'], failed)
    assert not row['passed'] and row['certificate'] is None
    ledger = read(row['evaluation'])
    assert ledger['failures'] == [check]
    assert set(ledger['checks']) == set(original['checks'])
    assert not (tmp_path/'failed/certificate.json').exists()
