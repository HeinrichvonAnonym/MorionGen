"""Small content-bound I/O shared by the four public cores."""
import json
from pathlib import Path
from ..artifacts import asset, identity, verify_asset, write_new


def read(ref):
    verify_asset(ref)
    return json.loads(Path(ref['path']).read_text())


DENIALS = dict(A_qualified=False, k2_0_allowed=False, inertia_verified=False,
               force_eligible=False, anatomical_bone_truth=False)
