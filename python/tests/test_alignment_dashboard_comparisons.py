from copy import deepcopy

from motiogen.evalkit.alignment.dashboard_comparisons import summarize_candidate, lowest_complete_maximum, bvh_summary


def example(label, upper, foot, missing=False):
    records = [{'source': {'sha256': 'record_a'}, 'frames': 20, 'role': 'validation',
                'native_implementation_diagnostic_passed': True,
                'parts': {name: {'fixed_local_mapping_vs_original_body_origin': {'distance_quantiles_m': [0, value/2, value, value, value]}}
                          for name, value in [('Head', upper), ('Foot', foot)]}}]
    expected = [{'result': {'sha256': 'record_a'}, 'frames': 20, 'role': 'validation'}]
    if missing: expected.append({'result': {'sha256': 'record_b'}, 'frames': 15, 'role': 'validation'})
    return summarize_candidate(label, records, expected, ['Head', 'Foot'], 'functional')


def test_best_is_one_complete_candidate_not_per_part_minima():
    older = example('older', .002, .010)
    newer = example('newer', .001, .012)
    best = lowest_complete_maximum([older, newer])
    assert best['label'] == 'older'
    assert best['upper_parts_max_m'] == .002
    assert not best['mixed_candidate'] and not best['A_qualified'] and not best['runtime_selection']


def test_partial_or_changed_reference_cannot_win():
    full = example('full', .002, .010)
    partial = example('partial', .0001, .001, missing=True)
    assert not partial['eligible_for_comparison']
    assert lowest_complete_maximum([full, partial]) is None
    different = deepcopy(full); different['cohort'] = [('other_record', 20)]
    assert lowest_complete_maximum([full, different]) is None


def test_failed_operator_cannot_win_even_with_lower_source_error():
    first = example('first', .002, .010)
    second = example('second', .001, .009)
    second['eligible_for_comparison'] = False
    assert lowest_complete_maximum([first, second]) is None


def test_bvh_reports_sampled_fk_separately_from_full_geometry():
    result = bvh_summary({'rows': [{'records': 3, 'frames': 500, 'FK_frames': 24,
                                   'actor_id': 'a', 'passed': True, 'position_max_m': 1e-14,
                                   'rotation_max_rad': 2e-15}]})
    assert result['geometry_frames'] == 500 and result['FK_frames'] == 24
    assert result['position_max_m'] == 1e-14 and not result['A_qualified']
