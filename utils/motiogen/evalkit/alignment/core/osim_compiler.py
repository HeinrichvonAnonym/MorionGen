"""FixedSkeleton -> zero-coupler OSIM and independent native readback.

Adapters supply the tree, units, world basis, local sites and offset convention.
There are no source-specific skeleton names here. Placeholder inertias carry
no mass/force qualification. Existing receipts can be checked without writing.
"""
import xml.etree.ElementTree as ET
import numpy as np
from ..articulated import FixedSkeleton, NativeOSIM, compile_osim
from ..declared_validation import source_fk
from ..articulated import assess_transfer
from ..transforms import numerical_precision
from ..world import WorldMapping
from ._io import verify_asset, DENIALS

POSITION_PRECISION_M = 1e-10


def evaluate_native(receipt, rotations_rad, root_translation_m):
    """Read-only source-model evaluation for public representation adapters."""
    audit_model(receipt)
    return NativeOSIM(receipt).evaluate(rotations_rad, root_translation_m)


def compare_native(predicted, reference, names, numeric):
    """SDK precision is distinct from the float64 compiler/formula bound."""
    return assess_transfer(predicted, reference, names, numerical_precision(**numeric))


def audit_model(receipt):
    verify_asset(receipt['model'])
    root = ET.parse(receipt['model']['path']).getroot()
    constraints = root.find('.//ConstraintSet/objects')
    forces = root.find('.//ForceSet/objects')
    if (constraints is not None and len(constraints)) or (forces is not None and len(forces)):
        raise ValueError('Pure kinematic compiler requires zero constraints and forces')
    return {'model': receipt['model'], 'constraints': 0, 'forces': 0,
            'couplers': 0, **DENIALS}


def compile_model(skeleton, output, *, actor_id, geometry_evidence, world_up,
                  landmarks=None, offset_frame='parent'):
    """Reuse the approved compiler; output and receipt must be NEW paths."""
    receipt = compile_osim(skeleton, output, actor_id=actor_id,
        geometry_evidence=geometry_evidence, world_up=world_up,
        landmarks=landmarks, offset_frame=offset_frame)
    audit_model(receipt)
    return receipt


def check_native_fk(receipt, rotations_rad, root_translation_m):
    """Check every supplied frame, with an explicit frame count (never imply all).

    Parent-offset recurrence is the existing independent source oracle. Child
    offsets use the same recurrence with the child's world rotation, matching
    the compiler's documented fixed child frame. No model fit is involved.
    """
    audit_model(receipt)
    sk = FixedSkeleton.from_dict(receipt['geometry'])
    q, root = np.asarray(rotations_rad, float), np.asarray(root_translation_m, float)
    if q.shape != (len(root), len(sk.names), 3) or root.shape != (len(q), 3) or not len(q):
        raise ValueError('Nonempty paired states required')
    if not np.isfinite(q).all() or not np.isfinite(root).all():
        raise ValueError('Finite coordinates required')
    expected = source_fk(sk.names, sk.parents, sk.orders, sk.offsets_m, q, root)
    convention = receipt['geometry'].get('offset_frame', 'parent')
    if convention == 'child':
        for j, parent in enumerate(sk.parents[1:], 1):
            expected[:, j, :3, 3] = expected[:, parent, :3, 3] + expected[:, j, :3, :3] @ sk.offsets_m[j]
    elif convention != 'parent':
        raise ValueError('Undeclared offset convention')
    actual = NativeOSIM(receipt).evaluate(q, root)
    p = float(np.linalg.norm(actual[..., :3, 3]-expected[..., :3, 3], axis=-1).max())
    r = float(np.max(abs(actual[..., :3, :3]-expected[..., :3, :3])))
    return {'status': 'passed' if max(p, r) <= POSITION_PRECISION_M else 'failed',
            'frames': len(q), 'native_FK_position_max_m': p,
            'native_FK_matrix_max': r, 'position_limit_m': POSITION_PRECISION_M,
            'offset_frame': convention, 'model': receipt['model'], **DENIALS}
