"""Signed Track B boundary; authorize actors before resolving any source path."""
import hashlib
import json
import os
from pathlib import Path
import re
from . import s9_load_access as base
from .kx1_access import ORIGINAL_SEALED, metadata_path, raw_payload

ROOT=base.ROOT
DISK=base.DISK
OUT=DISK/'outputs/20261130_kx2b_han_kxtest_blind'
ACTORS=('han/s003','han/s005','han/s007')
ANTHRO={'han/s003':(53.07,1.59),'han/s005':(90.70,1.95),'han/s007':(63.96,1.75)}
AUTH_SHA='e027749332d0ad0f8082709b59f9c8b5fe2256e7ff86773c833848d839533580'
SIGNED={'kx1_full_chain_freeze_manifest_v1.json':'45bfea62b4b16e491b062e43755ec1cfbb58f5c6fd371205301036b416c2f617',
        'kx2_blind_unsealing_protocol_v1.json':'bfc723e5beb59e6e7bc2b3366a57082e3eb0fc290a94605ad439e2d9a5aa5565'}
GRANTED={}
ANCESTORS=set()
SOURCE_TREES=set()
OPENED=False


def require_actor(actor):
    if actor not in ACTORS:raise PermissionError('KX2B_actor_before_path')
    return actor


def path_actor(path):
    s=os.fsdecode(path)
    m=re.search(r'(?:^|[/_])(s00[1-7])(?:[/_.]|$)',s,re.I)
    return 'han/'+m[1].lower() if m else None


def permanently_sealed(path):
    if metadata_path(path):return False
    s=os.fsdecode(path)
    if path_actor(s) in ACTORS and not s.startswith(('/synthetic/','/raw/')):
        # Remove only the newly authorized Han identity from the old policy.
        # An embedded s003/s005/s007 must never override another dataset seal.
        masked=re.sub(r'(^|[/_])s00[357](?=[/_.]|$)',r'\g<1>s001',s,flags=re.I)
        return ORIGINAL_SEALED(masked)
    return ORIGINAL_SEALED(s)


def sealed(path):
    if metadata_path(path):return False
    lexical=Path(os.path.abspath(os.fsdecode(path)))
    if lexical.is_relative_to(ROOT) and lexical.suffix in ('.py','.pyc','.cjs'):return False
    if permanently_sealed(path):return True
    s=os.fsdecode(path);p=Path(os.path.abspath(s));mode=os.environ.get('KX2B_MODE')
    if path_actor(s) in ACTORS and not OPENED and not p.is_relative_to(ROOT/'config'):
        return True
    payload=raw_payload(p) or ('/develop_logs/test_runs/' in str(p) and p.suffix.lower() in ('.npz','.npy','.bvh','.c3d','.csv','.trc','.mot','.sto','.zip'))
    if mode!='regression' and not p.is_relative_to(OUT) and payload:
        return str(p) not in GRANTED and str(p) not in ANCESTORS and not any(p.is_relative_to(root) for root in SOURCE_TREES)
    return False


def grant(actor,ref):
    require_actor(actor)
    if not OPENED:raise PermissionError('KX2B_opening_preflight_required')
    p=Path(os.path.abspath(ref['path']))
    if permanently_sealed(p):raise PermissionError('KX2B_permanent_seal_before_resolution')
    identity=path_actor(p)
    if identity is not None and identity!=actor:raise PermissionError('KX2B_mixed_actor_reference')
    if str(p) in GRANTED and GRANTED[str(p)]['sha256']!=ref['sha256']:raise ValueError('source_hash_conflict')
    GRANTED[str(p)]=dict(ref,actor=actor)
    ANCESTORS.update(str(x) for x in p.parents)
    return ref


def grant_source_tree(actor,path):
    require_actor(actor)
    if not OPENED:raise PermissionError('opening_preflight_required')
    root=DISK/'datasets/groundlink_v1/raw'/actor.split('/')[1]
    if Path(path)!=root:raise PermissionError('exact_actor_raw_tree_only')
    SOURCE_TREES.add(root)
    ANCESTORS.update(str(p) for p in root.parents)




def require_runtime():
    base.require_runtime()
    if base.OUT!=OUT or os.environ.get('KX2B_MODE') not in ('preflight','production','regression'):
        raise RuntimeError('KX2B_traced_runtime_required')


def read(path):
    require_runtime();return base.read(path)


def asset(path):
    require_runtime();return base.asset(path)


def verify(ref):
    require_runtime();return base.verify(ref)


def write(path,value):
    require_runtime();return base.write(path,value)


def install_guard():
    global OPENED
    if os.environ.get('KX2B_MODE') not in ('preflight','production','regression'):raise RuntimeError('KX2B_mode_required')
    # These control files are read before the actor boundary is opened.
    config=ROOT/'config/evalkit_osim_alignment_v1'
    auth=config/'kx2b_user_authorization_v1.json'
    if hashlib.sha256(auth.read_bytes()).hexdigest()!=AUTH_SHA:raise ValueError('authorization_tampered')
    for name,sha in SIGNED.items():
        if hashlib.sha256((config/name).read_bytes()).hexdigest()!=sha:raise ValueError('signed_manifest_tampered')
    if os.environ['KX2B_MODE']!='preflight':
        proof=json.loads((OUT/'protocol/frozen_preflight.json').read_text())
        if proof['verified_assets']!=946 or proof['signed_hashes']!=SIGNED or proof['authorization_sha256']!=AUTH_SHA:
            raise PermissionError('KX2B_frozen_preflight_missing')
        opening=json.loads((OUT/'protocol/opening.json').read_text())
        if opening['authorized_track']!='B' or opening['authorization_sha256']!=AUTH_SHA:
            raise PermissionError('KX2B_opening_receipt_missing')
        OPENED=True
    base.OUT=OUT;base.sealed=sealed
    denied=base.install_guard()
    import sys
    def no_root_enumeration(event,args):
        if event not in ('os.listdir','os.scandir') or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if p.is_relative_to(DISK/'datasets') and path_actor(p) not in ACTORS:
            raise PermissionError('KX2B_no_common_data_root_enumeration')
    sys.addaudithook(no_root_enumeration)
    return denied
