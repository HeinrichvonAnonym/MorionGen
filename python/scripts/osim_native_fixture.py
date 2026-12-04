#!/usr/bin/env python
"""Export independent native SDK probes in each baseline's registered Python.

This worker never imports OpenSim or a K solver. Artifacts are immutable and
include the source SDK and actual model-asset identities. The parent experiment
freezes this worker and the SDK before launching it.
"""
from __future__ import annotations
import argparse
import importlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.probes import known_states


def nvidia(spec, protocol, states=None):
    method = spec['method']; sys.path.insert(0, spec['repository'])
    # Kimodo's package initializer eagerly imports the text/inference stack.
    # Mount the original package as a namespace for this kinematics-only worker;
    # every skeleton/asset/FK module below is still the unchanged native source.
    # This avoids mutating the shared inference environment for an unrelated LLM
    # dependency conflict. The qualification excludes inference package startup.
    if method == 'kimodo':
        namespace = importlib.machinery.ModuleSpec(method, loader=None, is_package=True)
        namespace.submodule_search_locations = [str(Path(spec['repository']) / method)]
        sys.modules[method] = importlib.util.module_from_spec(namespace)
    definitions = importlib.import_module(method + '.skeleton.definitions')
    skeleton = getattr(definitions, spec['skeleton_class'])().double()
    parents = skeleton.joint_parents.cpu().numpy().astype(int)
    names = skeleton.bone_order_names
    joints = skeleton.neutral_joints.detach().cpu().numpy()
    offsets = joints - joints[parents]; offsets[0] = 0
    probes = known_states(len(names), **protocol['probes']) if states is None else dict(states)
    with torch.no_grad():
        r, p, _ = skeleton.fk(torch.tensor(probes['local_rotations']), torch.tensor(probes['root_m']))
    loaded = [asset(p) for p in sorted(Path(skeleton.folder).glob('*')) if p.is_file()]
    actual = {a['path']: a['sha256'] for a in loaded}
    if actual != {a['path']: a['sha256'] for a in spec['model_assets']}:
        raise ValueError('Actual native skeleton assets differ from the registration')
    return names, parents, offsets, probes, p.numpy(), r.numpy(), {
        'dtype': 'float64', 'reference': method + '.skeleton.SkeletonBase.fk',
        'rest_convention': 'native NPZ joints.p; BVH rest-pose mapping is a separate requirement',
        'assets': loaded, 'package_initializer': 'namespace-only' if method == 'kimodo' else 'native'}


def smpl(spec, protocol, states=None):
    sys.path.insert(0, spec['repository'])
    for path in spec.get('python_paths', []): sys.path.insert(0, path)
    method = spec['method']; path = spec['model_assets'][0]['path']
    from smplx.joint_names import JOINT_NAMES
    dtype = torch.float32 if method == 'chois' else torch.float64
    beta = torch.tensor([spec['shape']], dtype=dtype)
    # Freeze the actual native shape and gender; no gold-actor substitution.
    if method == 'primal':
        from primal.utils.body_models import SMPLXROTMAT
        from primal.utils.lbs import batch_rigid_transform
        model = SMPLXROTMAT(path, num_betas=len(spec['shape']), dtype=torch.float64).eval()
        parents = model.kintree_table[0].numpy().astype(int); parents[0] = -1
        def evaluate(rot, trans):
            return model(root_orient=rot[:, :1], pose_body=rot[:, 1:22],
                         betas=beta.expand(len(rot), -1), trans=trans).Jtr
    elif method == 'chois':
        from human_body_prior.body_model.body_model import BodyModel
        from human_body_prior.body_model.lbs import batch_rigid_transform
        model = BodyModel(bm_fname=path, num_betas=len(spec['shape']), dtype=dtype).eval()
        parents = model.kintree_table[0].numpy().astype(int); parents[0] = -1
        def evaluate(rot, trans):
            aa = torch.tensor(Rotation.from_matrix(rot.numpy().reshape(-1, 3, 3)).as_rotvec().reshape(len(rot), -1, 3), dtype=dtype)
            return model(root_orient=aa[:, 0], pose_body=aa[:, 1:22].reshape(len(rot), -1),
                         pose_hand=torch.zeros(len(rot), 90, dtype=dtype),
                         betas=beta.expand(len(rot), -1), trans=trans).Jtr
    elif method == 'dart':
        import smplx
        from smplx.lbs import batch_rigid_transform
        model = smplx.build_layer(path, model_type='smplx',
                                 gender=spec['gender'], ext='npz', num_pca_comps=12,
                                 dtype=torch.float64).eval()
        parents = model.parents.numpy().astype(int)
        def evaluate(rot, trans):
            return model(global_orient=rot[:, :1], body_pose=rot[:, 1:22],
                         betas=beta.expand(len(rot), -1), transl=trans).joints[:, :55]
    else:
        raise ValueError(method)
    # Full SDK skinning supplies the independent reference positions. The SDK's
    # own rigid-transform primitive supplies frame orientation (not our FK).
    n = len(parents)
    with torch.no_grad():
        neutral = evaluate(torch.eye(3, dtype=dtype).repeat(1, n, 1, 1), torch.zeros(1, 3, dtype=dtype))[0]
    probes = known_states(22, **protocol['probes']) if states is None else dict(states)
    rot = np.tile(np.eye(3), (len(probes['root_m']), n, 1, 1)); rot[:, :22] = probes['local_rotations']
    probe_angles = np.zeros((len(rot), n, 3)); probe_angles[:, :22] = probes['angles_rad']
    probes['angles_rad'] = probe_angles; probes['local_rotations'] = rot
    # SMPL transl displaces the native neutral pelvis, not an absolute root.
    trans = probes['root_m'].copy(); probes['root_m'] = trans + neutral[0].numpy()
    positions, frames = [], []
    with torch.no_grad():
        for start in range(0, len(rot), 16):
            r = torch.tensor(rot[start:start+16], dtype=dtype); t = torch.tensor(trans[start:start+16], dtype=dtype)
            positions.append(evaluate(r, t).numpy())
            _, a = batch_rigid_transform(r, neutral[None].expand(len(r), -1, -1),
                                         torch.tensor(parents), dtype=dtype)
            frames.append(a[:, :, :3, :3].numpy())
    joints = neutral.numpy(); offsets = joints - joints[parents]; offsets[0] = 0
    return JOINT_NAMES[:n], parents, offsets, probes, np.concatenate(positions), np.concatenate(frames), {
        'dtype': 'float32' if dtype == torch.float32 else 'float64',
        'reference': method + ' actual SDK skinning and its rigid-transform primitive',
        'assets': spec['model_assets'], 'shape': spec['shape'], 'gender': spec['gender'],
        'observed_rotation_indices': list(range(22)),
        'unobserved_extra_joints': 'native zero-pose template extension; never observations'}


def closd(spec, protocol, states=None):
    sys.path.insert(0, spec['repository'])
    from closd.utils.poselib.poselib.skeleton.skeleton3d import SkeletonTree, SkeletonState
    tree = SkeletonTree.from_mjcf(spec['model_assets'][0]['path'])
    parents = tree.parent_indices.numpy().astype(int); names = tree.node_names
    offsets = tree.local_translation.numpy().astype(float); offsets[0] = 0
    probes = known_states(len(names), **protocol['probes']) if states is None else dict(states)
    quat = Rotation.from_matrix(probes['local_rotations'].reshape(-1, 3, 3)).as_quat().reshape(-1, len(names), 4)
    # Poselib keeps its asset offsets in float32. Preserve native precision.
    state = SkeletonState.from_rotation_and_root_translation(tree, torch.tensor(quat, dtype=torch.float32),
                                                              torch.tensor(probes['root_m'], dtype=torch.float32), True)
    p = state.global_translation.numpy(); r = Rotation.from_quat(state.global_rotation.numpy().reshape(-1, 4)).as_matrix().reshape(-1, len(names), 3, 3)
    return names, parents, offsets, probes, p, r, {'dtype': 'float32',
        'reference': 'CLoSD native poselib SkeletonState on its MJCF', 'assets': spec['model_assets'],
        'scope': 'native kinematic asset; physics outputs and DOF policy checked separately'}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--method', required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); registration = json.loads(args.registration.read_text())
    spec = next(s for s in registration['methods'] if s['method'] == args.method)
    if Path(sys.executable).resolve() != Path(spec['python']).resolve(): raise ValueError('Wrong native environment')
    for ref in registration['identity']: verify_asset(ref)
    args.output.mkdir(parents=True, exist_ok=False); torch.set_num_threads(1)
    function = nvidia if args.method in ('ardy', 'kimodo') else closd if args.method == 'closd' else smpl
    names, parents, offsets, probes, positions, rotations, metadata = function(spec, registration['protocol'])
    # Source assets define the model; the mixed and microprobe states do not fit it.
    path = args.output / 'fixture.npz'
    np.savez_compressed(path, offsets_m=offsets, parents=parents, angles_rad=probes['angles_rad'],
                        root_m=probes['root_m'], positions_m=positions, rotations=rotations,
                        response_parent=probes['response_parent'])
    modules = sorted({str(Path(m.__file__).resolve()) for m in sys.modules.values()
                      if getattr(m, '__file__', None) and Path(m.__file__).is_file()
                      and any(token in m.__name__ for token in ('smplx', 'body_model', 'poselib', 'ardy', 'kimodo', 'primal.utils'))})
    write_new(args.output / 'receipt.json', {'schema': 'native-sdk-fixture-v1', 'method': args.method,
        'actor_id': 'virtual/' + args.method + '/' + spec['actor_key'], 'names': list(names),
        'fixture': asset(path), 'labels': probes['labels'], 'native': metadata,
        'loaded_sdk': [asset(p) for p in modules], 'python': sys.executable,
        'torch': torch.__version__, 'numpy': np.__version__, 'reference_origin': 'known_state',
        'geometry_origin': 'actual native asset; not fitted to probe states', 'k_fit_used': False})
    for ref in registration['identity']: verify_asset(ref)
    print(json.dumps({'method': args.method, 'frames': len(positions), 'parts': len(names)}), flush=True)


if __name__ == '__main__': main()
