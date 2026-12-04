from copy import deepcopy

import pytest

from motiogen.evalkit.alignment.optical_quality_update import extend_exact_coverage


def fixture():
    rows = [dict(member=str(i), source_id=str(i), sha256=str(i), frames=3, actor_id='andy/a',
                 source_quality_passed=i != 0, decision='exclude' if i == 0 else 'admit', reason='old')
            for i in range(15)]
    evidence = []
    for row in rows[1:]:
        bad = row['member'] == '1'
        evidence.append(dict(member=row['member'], actor_id=row['actor_id'], frames=3,
            role='calibration' if bad else 'development_validation', source=dict(row, role='calibration' if bad else 'development_validation'),
            original_column_order=['left_wrist', 'right_finger'], evidence={'path': row['member'], 'sha256': row['sha256']},
            exact_correspondence={'coverage': {'all_original_fields': {'missing_named_markers': []}},
                'distance_tolerance_m': 0., 'source_quality_passed': not bad,
                'faults': [{'group': 'all_original_fields', 'markers': ['left_wrist', 'right_finger'],
                            'frames': 1, 'frame_indices': [1]}] if bad else []}))
    return {'records': rows, 'policy': {'maximum_tail_fraction': .1}}, evidence


def test_full_field_defect_preserves_original_ledger_and_bad_calibration():
    prior, evidence = fixture(); untouched = deepcopy(prior)
    result = extend_exact_coverage(prior, evidence, .1)
    assert prior == untouched
    assert len(result['records']) == 15 and result['original_frames'] == 45
    assert result['actors'][0]['defective_records'] == 2
    assert result['actors'][0]['decision'] == 'exclude'
    assert result['calibration_defects'][0]['member'] == '1'
    assert result['records'][0]['source_quality_passed'] is False
    assert not result['A_passed'] and not result['other_source_admission_changed']
    assert result['retained_frames'] == 0


@pytest.mark.parametrize('mutation, match', [
    (lambda p, e: e.pop(), 'Complete retained'),
    (lambda p, e: e.append(e[0]), 'Complete retained'),
    (lambda p, e: e[0].update(actor_id='andy/wrong'), 'identity'),
    (lambda p, e: e[0]['source'].update(sha256='wrong'), 'identity'),
    (lambda p, e: e[0]['exact_correspondence'].update(distance_tolerance_m=.005), 'exact-identity'),
    (lambda p, e: e[0]['exact_correspondence'].update(source_quality_passed=True), 'exact-identity'),
    (lambda p, e: e[0]['exact_correspondence']['faults'][0].update(frame_indices=[4]), 'witness'),
])
def test_missing_changed_or_relaxed_source_evidence_rejected(mutation, match):
    prior, evidence = fixture(); mutation(prior, evidence)
    with pytest.raises(ValueError, match=match): extend_exact_coverage(prior, evidence, .1)


def test_tail_policy_cannot_be_adjusted_and_no_bad_prior_row_is_restored():
    prior, evidence = fixture()
    with pytest.raises(ValueError, match='tail policy'): extend_exact_coverage(prior, evidence, .2)
    evidence[0]['exact_correspondence'].update(faults=[], source_quality_passed=True)
    result = extend_exact_coverage(prior, evidence, .1)
    assert result['actors'][0]['decision'] == 'admit'
    assert result['records'][0]['decision'] == 'exclude'
