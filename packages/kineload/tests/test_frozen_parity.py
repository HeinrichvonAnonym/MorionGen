"""Actual frozen decoding/math on synthetic, non-benchmark payloads."""

import json
import os
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize(
    "adapter,representation,version", [("ardy", "rot6", "source-rest-rig-1"),
                                      ("ardy", "rot6", "source-rest-rig-3"), ("motionlcm", "pos2", "")]
)
def test_input_decoder_matches_frozen_bytes(tmp_path, adapter, representation, version):
    source = Path(__file__).resolve().parents[3]
    code = r"""
import numpy as np
from pathlib import Path
import sys
from kineload.io import asset
from kineload.backends.inputs import decode
from kineload.provenance import install_import_verifier
root=sys.argv[1];sys.path[:0]=[root+'/utils',root+'/utils/motiogen',root+'/python/scripts']
install_import_verifier('akx',root)
from motiogen.evalkit.alignment.s7_formats import decode as frozen,HUMANML,PARENTS22
folder=Path(sys.argv[2]);adapter=sys.argv[3];rep=sys.argv[4]
n=20;rng=np.random.default_rng(17);p=folder/'motion.npz'
np.savez(p,joints=rng.normal(size=(n,22,3)),global_rotations=np.tile(np.eye(3),(n,22,1,1)),joint_names=np.asarray(HUMANML),fps=np.array(50.))
refs=[asset(p)]
if rep=='rot6':
    from kineload.io import write_json
    refs.append(write_json(folder/'input_rig.json',dict(version=sys.argv[5],units='m',axes='right-handed Y-up',
        names=HUMANML,parents=PARENTS22,neutral_joints=rng.normal(size=(22,3)).tolist(),observed_nodes=[True]*21+[False],
        segment_frame_basis=np.tile(np.eye(3),(22,1,1)).tolist(),decoded_native_right_basis=np.eye(3).tolist(),
        canonical_basis=[[0,0,1],[0,1,0],[-1,0,0]])))
expected,_=frozen(adapter,refs)
m={'source_path':str(p),'source_format':rep,'has_head_rotation':rep=='rot6','extensions':{'input':{'adapter':adapter,'files':refs}},'up_axis':'Y'}
actual=decode(m)
for k in ('time','frames','position_valid','rotation_valid'):np.testing.assert_array_equal(actual[k],expected[k])
assert not actual['rotation_valid'].any() if rep=='pos2' else actual['rotation_valid'].any()
"""
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(Path(__file__).parents[1] / "src"),
    }
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            str(source),
            str(tmp_path),
            adapter,
            representation,
            version,
        ],
        check=True,
        env=env,
    )
