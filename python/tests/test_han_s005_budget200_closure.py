"""Reject any second variable or reuse of a budget-truncated calibration."""
from pathlib import Path
import ast
import copy
import json
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python/scripts'))
import osim_han_s005_budget200_closure as closure
import osim_han_optical_certificates_v2 as previous


def test_protocol_changes_exactly_one_value_and_no_other_bytes():
    old = previous.PROTOCOL.read_text()
    new = closure.PROTOCOL.read_text()
    assert new == old.replace('"calibration_max_iterations": 100',
                              '"calibration_max_iterations": 200')
    closure.require_budget_only(json.loads(old), json.loads(new), nested=True)


@pytest.mark.parametrize('key,value', [
    ('geometry_stop_m', .0002), ('history_max_age_s', .2),
    ('calibration_max_iterations', 201),
])
def test_reject_second_numerical_change(key, value):
    old = dict(calibration_max_iterations=100, geometry_stop_m=.0001,
               history_max_age_s=.1)
    new = dict(old, calibration_max_iterations=200)
    new[key] = value
    with pytest.raises(ValueError):
        closure.require_budget_only(old, new)


def test_reject_changed_calibration_or_marker_roles():
    old = json.loads(previous.PROTOCOL.read_text())
    for field in ('actors', 'roles'):
        new = json.loads(closure.PROTOCOL.read_text())
        new[field] = {}
        with pytest.raises(ValueError):
            closure.require_budget_only(old, new, nested=True)


def test_early_stop_must_be_first_and_before_old_cap():
    m = dict(geometry_stable=True, calibration_max_iterations=100,
             geometry_stop_m=.0001,
             history=[dict(geometry_change_max_m=.0002),
                      dict(geometry_change_max_m=.0001)])
    closure.require_early_stop(m)
    for bad in [dict(m, geometry_stable=False), dict(m, history=[]),
                dict(m, history=[m['history'][0]] * 99 + [m['history'][1]]),
                dict(m, history=[m['history'][1]] * 2),
                dict(m, geometry_stop_m=.0002)]:
        with pytest.raises(ValueError):
            closure.require_early_stop(bad)


def test_complete_record_solver_is_identical_to_frozen_v2():
    def function(module, name):
        tree = ast.parse(Path(module.__file__).read_text())
        return ast.dump(next(n for n in tree.body
                             if isinstance(n, ast.FunctionDef) and n.name == name),
                        include_attributes=False)
    assert function(closure, 'evaluate_record') == function(previous, 'evaluate_record')
    assert closure.adapter is previous.adapter
    assert closure.solver is previous.solver
    assert closure.cert is previous.cert


def test_architecture_keeps_every_previous_entry_and_only_appends():
    path = 'config/evalkit_osim_alignment_v1/active_architecture_v1.json'
    old = json.loads(subprocess.check_output(
        ['git', 'show', closure.BASE + ':' + path], cwd=ROOT))
    new = json.loads((ROOT / path).read_text())
    from test_alignment_core import assert_catalog_preserved
    assert_catalog_preserved(old, new)
    assert {'han_optical_v2_1_budget_closure_entries'} <= set(new) - set(old)
    assert new['han_optical_v2_1_budget_closure_entries']['only_new_IK_actor'] == 'han/s005'
