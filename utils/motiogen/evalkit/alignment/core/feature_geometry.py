"""Additive public access to existing feature math, without a source dependency.

Endpoint adapters reuse these exact numerical primitives. No existing public
entry, ROM set, acceptance limit or 17-body feature behavior is changed.
"""
from ...rom.geometry import ball_features, mirror, swing_matrix, TWIST_REFERENCE
from ..fixed_tree_ik import forward, local_rotations
