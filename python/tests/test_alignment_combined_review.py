import numpy as np
import pytest
from motiogen.evalkit.alignment.optical_pig_combined_review import failure_cohort, causal_audit


def test_cohort_retains_new_failures_outside_the_old_108_separately():
    stop = np.array([1, 1, 0, 1]); causal = np.array([0, 0, 0, 1]); combined = np.array([1, 0, 1, 0])
    assert failure_cohort(stop, causal, combined) == {'cohort_size': 2, 'resolved': 1, 'remaining': 1}


def test_future_or_failed_or_same_block_history_cannot_pass_causal_audit():
    z = {'time': np.arange(4) / 120, 'initial_analytic_source': np.arange(4)[:, None],
         'initial_history_source': np.array([-1, -1, 1, 1]), 'solver_status': np.ones(4)}
    assert causal_audit(z, .1, 2)['future_frame_uses'] == 0
    z['initial_analytic_source'][0] = 1
    with pytest.raises(ValueError, match='Future'): causal_audit(z, .1, 2)
    z['initial_analytic_source'][0] = 0; z['solver_status'][1] = 0
    with pytest.raises(ValueError, match='Failed'): causal_audit(z, .1, 2)
    z['solver_status'][1] = 1; z['initial_history_source'][3] = 2
    with pytest.raises(ValueError, match='completed'): causal_audit(z, .1, 2)
