import numpy as np
from motiogen.evalkit.alignment.optical_layout_screen import pair_metrics, summarize_group, grouping_evidence


def test_pairwise_coverage_and_rigid_world_motion_do_not_change_layout():
    template = np.array([[0., 0., 0.], [.2, 0., 0.], [0., .3, 0.]])
    p = np.repeat(template[None], 10, axis=0)
    angle = np.arange(10) * .2
    R = np.zeros((10, 3, 3)); R[:, 2, 2] = 1
    R[:, 0, 0] = R[:, 1, 1] = np.cos(angle)
    R[:, 0, 1] = -np.sin(angle); R[:, 1, 0] = np.sin(angle)
    p = np.einsum('tij,tmj->tmi', R, p) + np.arange(10)[:, None, None]
    p[0, 2] = np.nan
    r = pair_metrics(p, ['a', 'b', 'c'], ['a', 'b', 'c'])
    assert r['pairs']['a/b']['samples'] == 10
    assert r['pairs']['a/c']['samples'] == 9
    assert r['within_absolute_deviation_m']['max'] < 1e-14


def test_stable_within_motion_can_have_cross_motion_layout_jump_without_disposition():
    rows = []
    for i, length in enumerate([.1, .1, .2]):
        p = np.zeros((10 + i * 10, 2, 3)); p[:, 1, 0] = length
        rows.append({'motion': str(i), 'member': str(i), 'role': 'calibration' if i < 2 else 'development_validation',
                     'date': 'day1' if i < 2 else 'day2', 'seq': i, 'start_unix_s': i,
                     'qtm_calibration_references': ['q1' if i < 2 else 'q2'],
                     'groups': {'g': pair_metrics(p, ['a', 'b'], ['a', 'b'])}})
    g = summarize_group(rows, 'g')
    assert np.isclose(g['max_pair_span_m'], .1)
    assert np.isclose(g['motions'][2]['reference_rms']['rms_m'], .1)
    assert g['within_motion_p95_m']['max'] == 0
    assert g['grouping']['date']['between_fraction_of_median_vector_variation'] == 1
    assert 'excluded' not in g and 'passed' not in g


def test_missing_calibration_pair_is_not_invented_and_single_date_has_no_date_effect():
    g = grouping_evidence([[.1, np.nan], [.2, np.nan]], ['same', 'same'], ['a', 'b'])
    assert g['complete_pairs'] == 1
    assert g['between_fraction_of_median_vector_variation'] is None
    assert g['groups']['same']['pair_mean_m'][1] is None
