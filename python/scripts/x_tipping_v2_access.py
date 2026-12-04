"""Dev-only X-Tip boundary, installed before native imports and inherited by children."""
import os
import re
from pathlib import Path
from motiogen.evalkit.alignment import s8_core2a_v2_access as base
ROOT=base.ROOT;DISK=base.DISK
OUT=DISK/'outputs/20261201_x_tipping_v2_rigid_dev'
ACTORS=base.ACTORS;ANTHRO=base.ANTHRO
V1=base.V1;V2=base.OUT;X3=base.X3;FK_ROOT=base.FK_ROOT;PRIOR=base.PRIOR
original_sealed=base.sealed
REGRESSION_METADATA=set()
HISTORICAL_SEALED=None

def regression_sealed(path):
    """Previously authorized fixture policy; no Track A/B capability reused."""
    s=os.fsdecode(path);p=Path(os.path.abspath(s))
    if p.is_relative_to(Path('/home/heinrich/MorionGen')):return True
    if 'kx2a_k_heldout_blind' in s or 'kx2b_han_kxtest_blind' in s:return True
    if str(p) in REGRESSION_METADATA:return False
    global HISTORICAL_SEALED
    if HISTORICAL_SEALED is None:
        from motiogen.evalkit.alignment.s9_load_access import sealed as historical
        HISTORICAL_SEALED=historical
    return HISTORICAL_SEALED(s)

def sealed(path):
    s=os.fsdecode(path);p=Path(os.path.abspath(s))
    if p.is_relative_to(ROOT) and (p.suffix in ('.py','.cjs','.js') or p.is_relative_to(ROOT/'config')):return False
    if p.is_relative_to(Path('/home/heinrich/MorionGen')):return True
    if 'kx2a_k_heldout_blind' in s or 'kx2b_han_kxtest_blind' in s:return True
    if os.environ.get('X_TIP_V2_HISTORICAL_REGRESSION')=='1':return regression_sealed(path)
    return original_sealed(s)

def install():
    if os.environ.get('X_TIP_V2_TRACED')!='1':raise RuntimeError('full_path_trace_required')
    global HISTORICAL_SEALED
    from motiogen.evalkit.alignment.s9_load_access import sealed as historical
    HISTORICAL_SEALED=historical
    if os.environ.get('X_TIP_V2_HISTORICAL_REGRESSION')=='1':
        import json
        manifest=json.loads((ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json').read_text())
        REGRESSION_METADATA.update(str(ROOT/r['repo_path']) for r in manifest['assets'] if r.get('repo_path','').startswith('develop_logs/notes/'))
    base.OUT=OUT;base.sealed=sealed
    base.install_guard()
    import sys
    def no_payload_inventory(event,args):
        if event in ('os.listdir','os.scandir') and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.path.abspath(os.fsdecode(args[0])))
            if p.is_relative_to(DISK/'datasets'):raise PermissionError('XTip_no_raw_data_inventory')
    sys.addaudithook(no_payload_inventory)
    return base._INSTALLED

require_actor=base.require_actor;read=base.read;write=base.write;asset=base.asset;verify=base.verify

def arrays(actor,ref):
    require_actor(actor)
    found=re.search(r'(?:^|[/_])(s00[1-7])(?:[/_.]|$)',ref['path'])
    if found and actor!='han/'+found[1]:raise PermissionError('mixed_actor_array')
    verify(ref)
    import numpy as np
    with np.load(ref['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}
