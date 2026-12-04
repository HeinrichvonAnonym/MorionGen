import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]
from motiogen.evalkit.k.actor_prior.dev_gate import evaluate  # noqa: E402

RULE = {"metric": "head_relative_thorax_deg", "target": 5.0}


def acceptance(misses):
    required = [{"metric": m, "status": "target_failed"} for m in misses] + [{"metric": "directions_deg/trunk_axis", "status": "passed"}]
    return {clock: {"required": required, "temporal": [], "full_window_coverage": []} for clock in ("D_clock", "R_clock")}


def write_candidate(route, name, target_met, misses=(), fd=0.0, dr=6.0, hard=True):
    folder = route / "visited" / name
    folder.mkdir(parents=True)
    (folder / "review.json").write_text(json.dumps({"target_met": target_met, "hard_gates_passed": hard}))
    score = {"head_neck_rotation_comparisons": {"F-D": {"full": {"p95": fd}}, "D-R": {"full": {"p95": dr}}}}
    (folder / "native_score.json").write_text(json.dumps(score))
    for view in ("native", "export"):
        (folder / f"{view}_score.json.acceptance.json").write_text(json.dumps(acceptance(misses)))


def write_route(run, key, selected, candidates):
    route = run / "routes" / key
    for spec in candidates:
        write_candidate(route, **spec)
    (route / "result.json").write_text(json.dumps({"status": "completed", "selected": selected}))


class DevGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_met_and_head_transport_pass(self):
        write_route(self.run, "a", "c1", [{"name": "c1", "target_met": True}])
        write_route(self.run, "h", "c1", [{"name": "c1", "target_met": False, "misses": [RULE["metric"]]}])
        result = evaluate(self.run, ["a", "h"], RULE)
        self.assertTrue(result["passed"])
        self.assertEqual((result["met"], result["head_relaxed"]), (["a"], ["h"]))

    def test_head_relaxation_needs_transport_and_head_only(self):
        write_route(self.run, "fd", "c1", [{"name": "c1", "target_met": False, "misses": [RULE["metric"]], "fd": 0.1}])
        write_route(self.run, "dr", "c1", [{"name": "c1", "target_met": False, "misses": [RULE["metric"]], "dr": 4.0}])
        write_route(self.run, "more", "c1", [{"name": "c1", "target_met": False,
                                             "misses": [RULE["metric"], "directions_deg/right_foot_axis"]}])
        result = evaluate(self.run, ["fd", "dr", "more"], RULE)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed"], ["dr", "fd", "more"])

    def test_selector_failure_fails_gate(self):
        write_route(self.run, "s", "c1", [{"name": "c1", "target_met": False, "misses": ["directions_deg/right_foot_axis"]},
                                          {"name": "c2", "target_met": True}])
        result = evaluate(self.run, ["s"], RULE)
        self.assertFalse(result["passed"])
        self.assertEqual(result["selector_failed"], ["s"])
        self.assertEqual(result["rows"]["s"]["passing_candidates"], ["c2"])

    def test_hard_gate_and_missing_route_fail(self):
        write_route(self.run, "g", "c1", [{"name": "c1", "target_met": True, "hard": False}])
        result = evaluate(self.run, ["g", "absent"], RULE)
        self.assertFalse(result["passed"])
        self.assertEqual((result["failed"], result["missing"]), (["g"], ["absent"]))


if __name__ == "__main__":
    unittest.main()
