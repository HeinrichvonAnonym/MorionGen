from decimal import Decimal
from fractions import Fraction
import numpy as np
import pytest

from motiogen.evalkit.alignment.quantized_geometry import (
    rational_bounds, decimal_difference_bounds, integer_difference_bounds,
    squared_norm_bounds, frozen_pairs, assess_pairs)


def test_outward_binary_bounds_enclose_exact_extreme_integer_arithmetic():
    rng = np.random.default_rng(76125)
    a = rng.integers(-32767, 32767, (512, 3), dtype=np.int16)
    b = rng.integers(-32767, 32767, (512, 3), dtype=np.int16)
    scale = float(np.float32(.08609))
    lo, hi = integer_difference_bounds(a, b, scale)
    l2, h2 = squared_norm_bounds(lo, hi)
    s = Fraction.from_float(scale) / 1000
    for k in range(len(a)):
        delta = [int(y)-int(x) for x, y in zip(a[k], b[k])]
        exact_lo = sum((max(abs(x)-2, 0)*s)**2 for x in delta)
        exact_hi = sum(((abs(x)+2)*s)**2 for x in delta)
        assert Fraction.from_float(l2[k]) <= exact_lo
        assert Fraction.from_float(h2[k]) >= exact_hi
        # A tight enclosure, not merely a very large empirical allowance.
        assert abs(float(exact_lo)-l2[k]) < 1e-12
        assert abs(float(exact_hi)-h2[k]) < 1e-12


def test_decimal_tokens_remain_decimal_not_binary_approximation():
    a = ['-0.000075', '0.000000', '0.107692']
    b = ['0.000038', '-0.088057', '0.000369']
    lo, hi, _ = decimal_difference_bounds(a, b)
    for i in range(3):
        d = Fraction(Decimal(b[i]))-Fraction(Decimal(a[i])); q = Fraction(2, 1000000)
        assert Fraction.from_float(lo[i]) <= d-q
        assert Fraction.from_float(hi[i]) >= d+q
    lo, hi = rational_bounds(Fraction(1, 10))
    assert Fraction.from_float(lo) <= Fraction(1, 10) <= Fraction.from_float(hi)


def test_quantized_rigid_motion_passes_and_shape_drift_is_detected():
    definition = {'segments': [{'name': 'Head', 'points': {
        'a': {'source_tokens': ['0.000000', '0.000000', '0.000000']},
        'b': {'source_tokens': ['0.120000', '0.000000', '0.000000']}}}]}
    pairs = frozen_pairs(definition, ['a', 'b'])
    angles = np.linspace(-3, 3, 201)
    raw = np.zeros((len(angles), 2, 3)); raw[:, 0] = [.5, -.3, 1.1]
    raw[:, 1] = raw[:, 0] + .12*np.stack([np.cos(angles), np.sin(angles), np.zeros(len(angles))], -1)
    scale = float(np.float32(.09))
    words = np.trunc(raw*1000/scale).astype(np.int16)
    valid = np.ones(words.shape[:2], bool)
    reports, bad, sat = assess_pairs(words, valid, scale, pairs)
    assert not bad.any() and not sat.any()
    assert reports[0]['status'] == 'consistent_with_serialization_bounds'
    corrupt = words.copy(); corrupt[100, 1, 0] += 120
    _, bad, _ = assess_pairs(corrupt, valid, scale, pairs)
    assert np.flatnonzero(bad[0]).tolist() == [100]


def test_ambiguous_ownership_and_integer_boundaries_remain_in_denominator():
    point = {'source_tokens': ['0.000000']*3}
    definition = {'segments': [{'name': 'A', 'points': {'a': point, 'b': point}},
                               {'name': 'B', 'points': {'b': point, 'c': point}}]}
    pairs = frozen_pairs(definition, ['a', 'b', 'c'])
    assert all(not p['unique_ownership'] for p in pairs)
    words = np.zeros((1, 3, 3), dtype=np.int16); words[0, 1, 0] = 32767
    rows, bad, sat = assess_pairs(words, np.ones((1, 3), bool), 1., pairs)
    assert sat.all() and bad.all()
    assert all(r['status'] == 'contradicted' for r in rows)
    # Legitimate endpoint values do not by themselves prove saturation.
    words[:] = 32767
    rows, bad, at_edge = assess_pairs(words, np.ones((1, 3), bool), 1., pairs)
    assert not bad.any() and at_edge.all()
    assert all(r['valid_frames'] == 1 for r in rows)
    with pytest.raises(ValueError):
        integer_difference_bounds(words.astype(float), words, 1.)
