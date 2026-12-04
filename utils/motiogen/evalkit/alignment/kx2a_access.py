"""Signed Track A boundary; authorize actors before resolving any source path."""
import hashlib
import json
import os
from pathlib import Path
import re
from . import s9_load_access as base
from .kx1_access import ORIGINAL_SEALED, metadata_path, raw_payload
from .core.kx1_freeze import HELDOUT

ROOT=base.ROOT
DISK=base.DISK
OUT=DISK/'outputs/20261130_kx2a_k_heldout_blind'
ACTORS=tuple(sorted(HELDOUT))
AUTH_SHA='adde2b83317b8ba05ce4eefa6ebb3d4f131f8d825f05414fecd5c1c38716fa5e'
SIGNED={'kx1_full_chain_freeze_manifest_v1.json':'45bfea62b4b16e491b062e43755ec1cfbb58f5c6fd371205301036b416c2f617',
        'kx2_blind_unsealing_protocol_v1.json':'bfc723e5beb59e6e7bc2b3366a57082e3eb0fc290a94605ad439e2d9a5aa5565'}
GRANTED={}
ANCESTORS=set()
OPENED=False
BVH_ARCHIVE=DISK/'datasets/collaborate_mingei_mocap_v1/files/Television_AssemblyPackaging.zip'


def require_actor(actor):
    if actor not in ACTORS:raise PermissionError('KX2A_actor_before_path')
    return actor


def path_actor(path):
    s=os.fsdecode(path)
    m=re.search(r'Television_AssemblyPackaging[/_\-]+(Packaging|Television_Assembly)[/_\-]+(S\d{2})(?:[/_.\-]|$)',s)
    if m:return 'bvh/Television_AssemblyPackaging/'+m[1]+'/'+m[2]
    m=re.search(r'(?:andy[/_]+|Participant_)(\d+)(?:[/_.\-]|$)',s,re.I)
    return 'andy/'+m[1] if m else None


def permanently_sealed(path):
    if metadata_path(path):return False
    s=os.fsdecode(path)
    if Path(os.path.abspath(s))==BVH_ARCHIVE:return False  # Member guard below is mandatory.
    if ORIGINAL_SEALED(s):
        return path_actor(s) not in ACTORS or s.startswith(('/synthetic/','/raw/'))
    return False


def sealed(path):
    if permanently_sealed(path):return True
    s=os.fsdecode(path);p=Path(os.path.abspath(s));mode=os.environ.get('KX2A_MODE')
    if path_actor(s) in ACTORS and not OPENED and not p.is_relative_to(ROOT/'config'):
        return True
    payload=raw_payload(p) or ('/develop_logs/test_runs/' in str(p) and p.suffix.lower() in ('.npz','.npy','.bvh','.c3d','.csv','.trc','.mot','.sto','.zip'))
    if mode!='regression' and not p.is_relative_to(OUT) and payload:
        return str(p) not in GRANTED and str(p) not in ANCESTORS
    return False


def grant(actor,ref):
    require_actor(actor)
    if not OPENED:raise PermissionError('KX2A_opening_preflight_required')
    p=Path(os.path.abspath(ref['path']))
    if permanently_sealed(p):raise PermissionError('KX2A_permanent_seal_before_resolution')
    identity=path_actor(p)
    if identity is not None and identity!=actor:raise PermissionError('KX2A_mixed_actor_reference')
    if str(p) in GRANTED and GRANTED[str(p)]['sha256']!=ref['sha256']:raise ValueError('source_hash_conflict')
    GRANTED[str(p)]=dict(ref,actor=actor)
    ANCESTORS.update(str(x) for x in p.parents)
    return ref


def grant_bvh_archive(actor,ref=None):
    require_actor(actor)
    if not OPENED or not actor.startswith('bvh/'):raise PermissionError('BVH_container_actor_required')
    # The archive is an authorized container; every member still needs an exact
    # actor identity and per-record Phase A SHA before scientific use.
    r=ref or dict(path=str(BVH_ARCHIVE),sha256=None)
    if r['path']!=str(BVH_ARCHIVE):raise PermissionError('unregistered_BVH_container')
    GRANTED[str(BVH_ARCHIVE)]=dict(r,actor=actor)
    ANCESTORS.update(str(x) for x in BVH_ARCHIVE.parents)
    return r


def require_runtime():
    base.require_runtime()
    if base.OUT!=OUT or os.environ.get('KX2A_MODE') not in ('preflight','production','regression'):
        raise RuntimeError('KX2A_traced_runtime_required')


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
    if os.environ.get('KX2A_MODE') not in ('preflight','production','regression'):raise RuntimeError('KX2A_mode_required')
    # These control files are read before the actor boundary is opened.
    config=ROOT/'config/evalkit_osim_alignment_v1'
    auth=config/'kx2a_user_authorization_v1.json'
    if hashlib.sha256(auth.read_bytes()).hexdigest()!=AUTH_SHA:raise ValueError('authorization_tampered')
    for name,sha in SIGNED.items():
        if hashlib.sha256((config/name).read_bytes()).hexdigest()!=sha:raise ValueError('signed_manifest_tampered')
    if os.environ['KX2A_MODE']!='preflight':
        proof=json.loads((OUT/'protocol/frozen_preflight.json').read_text())
        if proof['verified_assets']!=946 or proof['signed_hashes']!=SIGNED or proof['authorization_sha256']!=AUTH_SHA:
            raise PermissionError('KX2A_frozen_preflight_missing')
        opening=json.loads((OUT/'protocol/opening.json').read_text())
        if opening['authorized_track']!='A' or opening['authorization_sha256']!=AUTH_SHA:
            raise PermissionError('KX2A_opening_receipt_missing')
        OPENED=True
    base.OUT=OUT;base.sealed=sealed
    denied=base.install_guard()
    import sys
    def no_root_enumeration(event,args):
        if event not in ('os.listdir','os.scandir') or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if p.is_relative_to(DISK/'datasets') and path_actor(p) not in ACTORS:
            raise PermissionError('KX2A_no_common_data_root_enumeration')
    sys.addaudithook(no_root_enumeration)
    import zipfile
    original=zipfile.ZipFile.open
    def members(z,name,mode='r',*args,**kwargs):
        if Path(os.path.abspath(z.filename))==BVH_ARCHIVE:
            member=name.filename if isinstance(name,zipfile.ZipInfo) else name
            actor=path_actor(member)
            require_actor(actor)
            if not member.endswith('.bvh'):raise PermissionError('BVH_payload_only')
            with (OUT/'logs/bvh_member_access.jsonl').open('a') as f:
                f.write(json.dumps(dict(actor=actor,member=member,mode=mode))+'\n')
        return original(z,name,mode,*args,**kwargs)
    zipfile.ZipFile.open=members
    return denied
