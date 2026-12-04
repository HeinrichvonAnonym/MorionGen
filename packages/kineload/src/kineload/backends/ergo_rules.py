"""Pure interval adapters around the frozen RULA/REBA table implementation."""

import math

CLASSES = ("unmeasurable", "certain_risk", "indeterminate", "certain_acceptable")
LOAD_SOURCES = {
    "RULA": "https://www.ergo.human.cornell.edu/Pub/AHquest/RULAworksheet.pdf",
    "REBA": "https://ergo.human.cornell.edu/Pub/AHquest/Cornell_REBA.pdf",
}


def load_inputs(loads, support_regime):
    hands = [
        v for v in loads if v["kind"] in ("hand_wrench_known", "object_inertia_mass")
    ]
    other = [
        v
        for v in loads
        if v["kind"]
        not in (
            "foot_grf_predicted",
            "foot_grf_measured",
            "zero_foot",
            "hand_wrench_known",
            "object_inertia_mass",
        )
    ]
    mass = None
    reason = "unknown external load"
    if not hands and not other and support_regime == "ground_only":
        mass, reason = 0.0, "ground_only and no declared external hand/object load"
    elif hands and not other:
        masses = [v.get("constant_mass_kg") for v in hands]
        if all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v >= 0
            for v in masses
        ):
            mass, reason = (
                float(sum(masses)),
                "sum of explicitly declared independent channel masses",
            )
    if mass is None:
        rula, reba, coupling = list(range(4)), list(range(4)), list(range(4))
    elif mass == 0:
        rula, reba, coupling = [0], [0], [0]
    else:
        # Mass is known; duty cycle, shock and grip quality are not. Keep the
        # admissible outer interval, never infer mass from a dynamic wrench.
        rula_base = 0 if mass < 2 else 1 if mass <= 10 else 3
        reba_base = 0 if mass < 5 else 1 if mass <= 10 else 2
        rula, reba, coupling = (
            list(range(rula_base, 4)),
            [reba_base, reba_base + 1],
            list(range(4)),
        )
    return {
        "load_score_a": rula,
        "load_score_b": rula,
        "load_score": reba,
        "coupling_score": coupling,
    }, {
        "mass_kg": mass,
        "reason": reason,
        "declared_channels": loads,
        "RULA_load_scores": rula,
        "REBA_load_scores": reba,
        "unknown_modifiers": (
            [] if mass == 0 else ["duty_cycle", "shock", "grip_quality"]
        ),
        "mass_rule_sources": LOAD_SOURCES,
        "dynamic_wrench_to_mass_inference": False,
    }


def score_interval(inputs, method, bound_deg, scorer=None):
    if scorer is None:
        from motiogen.ergonomics import score as scorer
    variants = [inputs]
    upper = inputs.get("upper_arm_flexion_deg")
    if upper is not None and upper >= bound_deg:
        variants = [
            {**inputs, "upper_arm_flexion_deg": angle} for angle in (90.0, 91.0)
        ]
    scores, missing = set(), set()
    for variant in variants:
        result = scorer(variant, method)
        scores.update(result["possible_scores"])
        missing.update(result["missing_inputs"])
    return [min(scores), max(scores)], sorted(missing)


def frame_class(bounds, measurable, threshold):
    if not measurable:
        return "unmeasurable"
    if bounds[0] >= threshold:
        return "certain_risk"
    return "indeterminate" if bounds[1] >= threshold else "certain_acceptable"
