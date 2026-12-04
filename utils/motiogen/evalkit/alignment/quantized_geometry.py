"""Outward bounds for declared local distances and integer C3D quantization.

No alignment residual sets a tolerance here. A signed-integer C3D conversion
loses less than one POINT:SCALE unit per Cartesian coordinate (allowing either
truncation or rounding). The observed difference of two points therefore has
at most two units of error per component. MVNX decimal declarations are bounded
by one last written decimal place, again allowing truncation or rounding.

These are necessary, per-pair rigid-geometry consistency tests, not sufficient
proof of a simultaneous rigid pose, and never a sensor/anatomical error bound.
All arithmetic bounds enclose the exact binary/decimal inputs; no empirical
operation count or tolerance derived from validation data is used.
"""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from itertools import combinations
import numpy as np


def rational_bounds(value):
    """Smallest adjacent binary64 enclosure of an exact rational number."""
    value = Fraction(value)
    rounded = float(value)
    if not np.isfinite(rounded):
        raise ValueError('Finite representable rational required')
    exact = Fraction.from_float(rounded)
    return (np.nextafter(rounded, -np.inf) if exact > value else rounded,
            np.nextafter(rounded, np.inf) if exact < value else rounded)


def _down(x):
    return np.nextafter(x, -np.inf)


def _up(x):
    return np.nextafter(x, np.inf)


def squared_norm_bounds(lower, upper):
    """Enclose squared Euclidean norm for an axis-aligned interval box."""
    lower, upper = np.broadcast_arrays(np.asarray(lower, float), np.asarray(upper, float))
    if lower.shape[-1:] != (3,) or not np.isfinite([lower, upper]).all() or np.any(lower > upper):
        raise ValueError('Ordered finite 3D interval endpoints required')
    nearest = np.where(lower > 0., lower, np.where(upper < 0., -upper, 0.))
    farthest = np.maximum(abs(lower), abs(upper))
    low = np.maximum(0., _down(nearest * nearest))
    high = _up(farthest * farthest)
    # Explicit binary additions: no BLAS/reduction-order assumption.
    return (np.maximum(0., _down(_down(low[..., 0] + low[..., 1]) + low[..., 2])),
            _up(_up(high[..., 0] + high[..., 1]) + high[..., 2]))


def decimal_difference_bounds(left_tokens, right_tokens):
    """Exact decimal difference plus two independent full decimal quanta."""
    if len(left_tokens) != 3 or len(right_tokens) != 3:
        raise ValueError('Three original decimal tokens required')
    lower, upper, steps = [], [], []
    for left, right in zip(left_tokens, right_tokens):
        a, b = Decimal(left), Decimal(right)
        if not a.is_finite() or not b.is_finite():
            raise ValueError('Finite original tokens required')
        qa = Fraction(10) ** a.as_tuple().exponent
        qb = Fraction(10) ** b.as_tuple().exponent
        delta = Fraction(b) - Fraction(a)
        lower.append(rational_bounds(delta - qa - qb)[0])
        upper.append(rational_bounds(delta + qa + qb)[1])
        steps.append([str(qa), str(qb)])
    return np.array(lower), np.array(upper), steps


def integer_difference_bounds(left_words, right_words, scale_mm):
    """Integer subtraction is exact; POINT:SCALE is its exact float32 value."""
    a, b = np.asarray(left_words), np.asarray(right_words)
    if (a.shape != b.shape or a.shape[-1:] != (3,)
            or a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu'
            or np.any(a < -32768) or np.any(a > 32767)
            or np.any(b < -32768) or np.any(b > 32767)):
        raise ValueError('Paired raw signed-16-bit point words required')
    if not np.isfinite(scale_mm) or scale_mm <= 0 or float(np.float32(scale_mm)) != scale_mm:
        raise ValueError('Original positive float32 POINT:SCALE required')
    scale = Fraction.from_float(float(scale_mm)) / 1000
    sl, sh = rational_bounds(scale)
    delta = (b.astype(np.int64) - a.astype(np.int64)).astype(float)
    # Integer interval endpoints are exactly representable in binary64.
    low, high = delta - 2., delta + 2.
    lower = _down(np.where(low < 0, low * sh, low * sl))
    upper = _up(np.where(high < 0, high * sl, high * sh))
    return lower, upper


def frozen_pairs(definition, exported_names):
    """All source-owned pairs, with ownership ambiguity preserved verbatim."""
    names = list(exported_names)
    if not names or len(names) != len(set(names)):
        raise ValueError('Distinct exported columns required')
    owners = {n: [s['name'] for s in definition['segments'] if n in s['points']] for n in names}
    if any(not v for v in owners.values()):
        raise ValueError('Point absent from literal native definition')
    rows = []
    for segment in definition['segments']:
        points = segment['points']
        for a, b in combinations([n for n in points if n in owners], 2):
            low, high, steps = decimal_difference_bounds(points[a]['source_tokens'], points[b]['source_tokens'])
            l2, h2 = squared_norm_bounds(low, high)
            rows.append({'body': segment['name'], 'points': [a, b],
                         'columns': [names.index(a), names.index(b)],
                         'unique_ownership': len(owners[a]) == len(owners[b]) == 1,
                         'owners': [owners[a], owners[b]],
                         'decimal_quantum_m': steps,
                         'declared_squared_length_interval_m2': [float(l2), float(h2)]})
    return rows


def assess_pairs(words, valid, scale_mm, pairs):
    """Every valid frame is tested, including valid integer-domain endpoints.

    A value of 32767/-32768 alone is not evidence of clipping: both are legal
    signed integer values and may be produced by a conforming quantizer. Keep
    their locations visible, but do not omit their invariant checks. Actual
    clipping/corrupt writing is outside the stipulated format quantization
    model and can be refuted by these checks, never ruled out by them alone.
    """
    words, valid = np.asarray(words), np.asarray(valid, bool)
    if words.ndim != 3 or words.shape[-1] != 3 or valid.shape != words.shape[:2]:
        raise ValueError('Raw point words and masks must share one original clock')
    reports, masks, boundary_masks = [], [], []
    for pair in pairs:
        a, b = pair['columns']
        eligible = valid[:, a] & valid[:, b]
        boundary = eligible & np.any((words[:, [a, b]] <= -32768) | (words[:, [a, b]] >= 32767), axis=(1, 2))
        low, high = integer_difference_bounds(words[:, a], words[:, b], scale_mm)
        l2, h2 = squared_norm_bounds(low, high)
        reference_low, reference_high = pair['declared_squared_length_interval_m2']
        contradiction = eligible & ((h2 < reference_low) | (l2 > reference_high))
        reports.append({**pair, 'total_frames': len(words), 'valid_frames': int(eligible.sum()),
                        'integer_boundary_frames': int(boundary.sum()), 'contradicted_frames': int(contradiction.sum()),
                        'first_contradicted_frames': np.flatnonzero(contradiction)[:16].tolist(),
                        'status': ('contradicted' if contradiction.any() else 'no_observation' if not eligible.any()
                                   else 'consistent_with_serialization_bounds')})
        masks.append(contradiction); boundary_masks.append(boundary)
    return reports, np.asarray(masks, bool), np.asarray(boundary_masks, bool)
