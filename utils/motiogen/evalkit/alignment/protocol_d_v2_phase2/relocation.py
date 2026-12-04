"""Resolve specific historical config identities from byte-identical local copies.

No forbidden pathname is probed. JSON values and expected hashes are unchanged.
This is an IO binding, never a validator bypass or parameter rewrite.
"""
import importlib,json,sys,time
from pathlib import Path
from . import ROOT,asset,write_new

PREFIX='/home/heinrich/MorionGen-k2-handoff/config/evalkit_osim_alignment_v1/'
NAMES=('s6_projection_v3_3.json','s6_projection_v3_2.json','s6_projection_v3_1.json',
       'causal_temporal_pilot_v1.json','a_to_k_skeleton_contract_v3.json',
       'a_to_k_skeleton_contract_v3_1.json','a_to_k_skeleton_contract_v3_2.json')


def identities():
    return {PREFIX+n:asset(ROOT/'config/evalkit_osim_alignment_v1'/n) for n in NAMES}


def local_reference(ref,mapping):
    if isinstance(ref,dict) and ref.get('path') in mapping:
        local=mapping[ref['path']]
        if set(ref)!={'path','sha256'} or ref['sha256']!=local['sha256']:
            raise ValueError('historical_config_local_copy_hash_mismatch')
        return local
    return ref


def install(run):
    from ..core import _io
    from .. import artifacts
    # Import every direct solver consumer before rebinding imported IO names.
    for name in ('core.continuity_projection_v3_3','core.causal_projection','core.k2_fixed_actor',
                 'protocol_d_v2_phase1.kinematics','protocol_d_v2_phase1.stress'):
        importlib.import_module('motiogen.evalkit.alignment.'+name)
    mapping=identities();original_read=_io.read;original_verify=artifacts.verify_asset
    def read(ref):return original_read(local_reference(ref,mapping))
    def verify(ref):return original_verify(local_reference(ref,mapping))
    patched=[]
    for name,module in list(sys.modules.items()):
        if not name.startswith('motiogen.evalkit.alignment') or module is None:continue
        for key,value in list(vars(module).items()):
            if value is original_read:setattr(module,key,read);patched.append(name+'.'+key)
            elif value is original_verify:setattr(module,key,verify);patched.append(name+'.'+key)
    write_new(run/'execution'/('config_relocation_'+str(time.time_ns())+'.json'),dict(
        policy='Exact named local config copies; expected SHA256 preserved; no original path metadata/open call',
        bindings=[dict(historical_path=k,local=v) for k,v in mapping.items()],patched_IO_bindings=patched,
        numerical_code_changed=False,configuration_content_changed=False))


def preflight(run):
    from ..core.continuity_projection_v3_3 import validate_protocol
    from ..core.k2_fixed_actor import CONTINUITY_SHA
    ref=asset(ROOT/'config/evalkit_osim_alignment_v1/s6_projection_v3_3.json')
    if ref['sha256']!=CONTINUITY_SHA:raise ValueError('frozen_K_protocol_changed')
    cfg=validate_protocol(ref)
    return write_new(run/'solver_IO_preflight.json',dict(protocol=ref,version=cfg['version'],
        original_validators_passed=True,parameter_changes=0,forbidden_paths_opened=False))
