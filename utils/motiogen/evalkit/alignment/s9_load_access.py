"""X5 process boundary: authorize identities before touching source paths."""
from pathlib import Path
import hashlib
import json
import os
import re
import stat
import sys

ROOT = Path('/home/heinrich/MorionGen-k2-handoff')
DISK = Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen')
OUT = DISK / 'outputs/20261130_s9_load_gc_orthoload'
V2 = DISK / 'outputs/20261129_s8_core2a_v2_han_xpred_and_propagation'
V1 = DISK / 'outputs/20261129_s8_core2a_han_xpred_and_propagation'
X3 = DISK / 'outputs/20261129_s8_core1_han_force_audit_and_closure'
FK_ROOT = DISK / 'outputs/20261129_s8_prep_part2_han_k2_stress'
PRIOR = DISK / 'outputs/20261129_s8_prep_han_kxdev_and_k2_stress'
ACTORS = ('han/s001', 'han/s002', 'han/s004', 'han/s006')
ANTHRO = {'han/s001': (69.86, 1.68), 'han/s002': (66.68, 1.70),
          'han/s004': (71.67, 1.82), 'han/s006': (48.99, 1.53)}
FLAGS = dict(force_eligible=False, X_qualified=False, inertia_verified=False,
             A_qualified=False, k2_0_allowed=False, anatomical_bone_truth=False)
_INSTALLED = None


def require_actor(actor):
    if actor not in ACTORS:
        raise PermissionError('X5_actor_not_authorized')
    return actor.split('/')[1]


def source_root(actor, layer='raw'):
    sid = require_actor(actor)
    if layer not in ('raw', 'force_raw'):
        raise ValueError('unregistered_source_layer')
    return DISK / 'datasets/groundlink_v1' / layer / sid


def sealed(path):
    s = os.fsdecode(path)
    lexical = Path(os.path.abspath(s))
    if (s.endswith(('.py', '.pyc', '.cjs')) and lexical.is_relative_to(ROOT)) or any(
            lexical.is_relative_to(p) for p in (ROOT/'config',Path('/home/heinrich/MorionGen/config'))):
        return False  # Source code / split declarations are not actor payloads.
    if ('datasets/grand_challenge_kneeloads_v1' in s and '/2.DataforSecondCompetition' in s and os.environ.get('X5_GC_REGRESSION')!='1') or ('datasets/orthoload_v1' in s and s.lower().endswith(('.mp4','.avi'))):
        return True
    if 'datasets/orthoload_v1/akf/' in s and s.lower().endswith('.akf') and not re.fullmatch(r'wp[1-5]_[0-9]{6}_[0-9]+_[0-9]+\.akf',lexical.name.lower()):return True
    if external_locked(s):
        return True
    return bool(re.search(r'(?:^|[/_])(s003|s005|s007)(?:[/_.]|$)', s, re.I)
                or 'Television_AssemblyPackaging' in s
                or re.search(r'(?:andy[/_]+|Participant_)(541|5535|9266|9875|5124|909|2193|8524)(?:\D|$)', s)
                or ('5319' in s and 'S2T2' in s)
                or re.search(r'/(?:benchmark|Benchmark)/(?:heldout|test|tasks|rows)(?:/|$)', s))


def external_locked(path):
    s = os.fsdecode(path).lower()
    lexical = Path(os.path.abspath(os.fsdecode(path)))
    if (s.endswith(('.py', '.pyc', '.cjs')) and lexical.is_relative_to(ROOT)) or any(
            lexical.is_relative_to(p) for p in (ROOT/'config',Path('/home/heinrich/MorionGen/config'))):
        return False
    # Mixed historical prescreen roots may expose Han only through explicit
    # /han/ descendants; never enumerate the common root.
    if 'han_opencap_prescreen' in s and '/han/' in s:
        return False
    if 'opencap' in s:
        subject=re.search(r'subject(\d+)(?:[/_.]|$)',s)
        # subject2 is explicitly authorized ONLY for restored historical tests;
        # formal CLI/member guards independently require the six certified IDs.
        if subject and int(subject[1]) not in (2,3,4,5,9,10,11):return True
    return any(k in s for k in ('grouvel', '/laas'))


def han_index_ancestor(path):
    """Only traversal metadata for the historical Han regression index.

    This does not authorize opening or enumerating the mixed-source parent.
    The full requested leaf must already be an authorized /han/ descendant.
    """
    if '20261127_han_opencap_prescreen' not in os.fsdecode(path):return False
    p=Path(os.path.abspath(os.fsdecode(path)))
    roots=(ROOT/'develop_logs/test_runs/20261127_han_opencap_prescreen',
           DISK/'outputs/20261127_han_opencap_prescreen')
    return any(p in (r,r/'run_v1',r/'run_v1/han') for r in roots)


def install_guard():
    """Guard Python opens AND metadata/enumeration; strace also covers native IO.

    This is not an OS sandbox. Native model inputs are content-pinned and the
    separate whole-process syscall audit is mandatory, including child workers.
    """
    global _INSTALLED
    if _INSTALLED is not None:
        return _INSTALLED
    denied = []
    _INSTALLED = denied
    resolving = False
    original = {k: getattr(os, k) for k in ('stat', 'lstat', 'listdir', 'scandir', 'readlink')}

    def resolve_checked(s):
        """Inspect a symlink's target string before any target metadata probe."""
        pending=os.path.abspath(s).split('/'); resolved='/'; links=0
        while pending:
            part=pending.pop(0)
            if not part or part=='.':continue
            if part=='..':resolved=os.path.dirname(resolved);continue
            candidate=os.path.join(resolved,part)
            han_traversal=han_index_ancestor(candidate) and 'han_opencap_prescreen' in s and '/han/' in s
            if sealed(candidate) and not han_traversal:
                denied.append(candidate);raise PermissionError('X5_sealed_path_before_resolution')
            try:mode=original['lstat'](candidate).st_mode
            except (FileNotFoundError,NotADirectoryError):resolved=candidate;continue
            if stat.S_ISLNK(mode):
                target=original['readlink'](candidate)
                expanded=os.path.join(target if os.path.isabs(target) else os.path.join(resolved,target),*pending)
                if sealed(expanded):
                    denied.append(expanded);raise PermissionError('X5_sealed_symlink_before_target_probe')
                links+=1
                if links>40:raise OSError('X5_symlink_loop')
                pending=expanded.split('/');resolved='/'
            else:resolved=candidate
        return Path(resolved)

    def check(path, writing=False, listing=False, entry=False):
        nonlocal resolving
        if resolving or not isinstance(path, (str, bytes, os.PathLike)):
            return
        s = os.fsdecode(path)
        if sealed(s):
            denied.append(s)
            raise PermissionError('X5_sealed_path_before_resolution')
        lexical = Path(os.path.abspath(s))
        if os.environ.get('X4_OPENCAP_REGRESSION')!='1' and ('/datasets/opencap_' in s or ('han_opencap_prescreen' in s and '/opencap/' in s)) and '/emg/' not in s.lower() and not s.lower().endswith('.emg'):
            raise PermissionError('X5_OpenCap_production_EMG_only')
        if writing and not lexical.is_relative_to(OUT) and str(lexical) not in ('/dev/null','/dev/tty'):
            raise PermissionError('X5_external_output_rejected_before_resolution')
        resolving = True
        try:
            p = resolve_checked(os.path.dirname(os.path.abspath(s))) / os.path.basename(s) if entry else resolve_checked(s)
        finally:
            resolving = False
        if sealed(str(p)):
            denied.append(s)
            raise PermissionError('X5_sealed_symlink')
        if writing and not p.is_relative_to(OUT) and str(p) not in ('/dev/null', '/dev/tty'):
            raise PermissionError('X5_external_outputs_only: ' + str(p))
        main = Path('/home/heinrich/MorionGen')
        if p.is_relative_to(main) and not any(p.is_relative_to(main / x) for x in
                ('config', 'plans', 'develop_logs/notes', '.git')):
            raise PermissionError('X5_main_tree_reference_scope')
        if listing and any(p == DISK / 'datasets/groundlink_v1' / x for x in ('raw', 'force_raw')):
            raise PermissionError('X5_no_shared_actor_root_inventory')

    def hook(event, args):
        if event == 'open':
            mode, flags = args[1], args[2] or 0
            writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(
                flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
            check(args[0], writing=writing)
        elif event in ('os.listdir', 'os.scandir'):
            check(args[0], listing=True)
        elif event in ('os.mkdir', 'os.chmod'):
            check(args[0], writing=True)
        elif event in ('os.remove', 'os.rmdir'):
            check(args[0], writing=True, entry=True)
        elif event == 'os.rename':
            check(args[0], writing=True, entry=True)
            check(args[1], writing=True, entry=True)
        elif event == 'os.link':
            check(args[0])  # Existing immutable input is read, not overwritten.
            check(args[1], writing=True, entry=True)
        elif event == 'os.symlink':
            # A link target is a string, not a path being accessed. Do not
            # resolve it while creating disposable output-alias fixtures.
            check(args[1], writing=True, entry=True)
    sys.addaudithook(hook)
    for name, fn in original.items():
        def wrapped(path='.', *args, _fn=fn, _name=name, **kwargs):
            check(path, listing=_name in ('listdir', 'scandir'))
            return _fn(path, *args, **kwargs)
        setattr(os, name, wrapped)
    verify(read(OUT/'protocol/preregistration.json'))
    install_member_guard()
    return denied


def require_runtime():
    """Fail before file IO when an entrypoint bypasses the traced launcher."""
    required=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')
    if (_INSTALLED is None or os.environ.get('X4_PROCESS_GUARD')!='1'
            or os.environ.get('X4_TRACED')!='1'
            or sys.executable!='/home/heinrich/.local/share/opensim-api/bin/python'
            or any(os.environ.get(k)!='1' for k in required)):
        raise RuntimeError('X5_requires_traced_guarded_fixed_Python_launcher')


def read(path):
    require_runtime()
    if isinstance(path, dict):
        verify(path)
        path = path['path']
    return json.loads(Path(path).read_text())


def asset(path):
    require_runtime()
    p = Path(path)
    if sealed(str(p)):
        raise PermissionError('X5_sealed_hash')
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return dict(path=str(p), sha256=h.hexdigest())


def verify(ref):
    if asset(ref['path'])['sha256'] != ref['sha256']:
        raise ValueError('X5_input_changed: ' + ref['path'])


def write(path, value):
    require_runtime()
    p = Path(path)
    if not p.resolve().is_relative_to(OUT):
        raise PermissionError('X5_external_result_only')
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x:x.item() if hasattr(x,'item') else x.tolist()) + '\n'
    if p.exists():
        if p.read_text() != text:
            raise FileExistsError('X5_immutable_result: ' + str(p))
    else:
        p.write_text(text)
    return asset(p)


SUBJECTS=(3,4,5,9,10,11)
ARCHIVE=DISK/'datasets/opencap_labvalidation_v1/files/LabValidation_withoutVideos.zip'

def require_subject(subject,regression=False):
    if subject not in SUBJECTS and not (regression and subject==2):
        raise PermissionError('X5_subject_not_authorized')
    return subject


def install_member_guard():
    """Guard uncompressed archive payloads, including historical test readers.

    strace cannot see members inside a ZIP; these receipts complement it.
    Denied identities are rejected before any compressed member is opened.
    """
    import zipfile
    original=zipfile.ZipFile.open
    d=read(ROOT/'config/evalkit_osim_alignment_v1/opencap_optical_disposition_v2.json')
    rows=d.get('records',d.get('rows'))
    dynamic={(r['actor_id'].split('/')[1],r['motion']) for r in rows if r['actor_id'].split('/')[1] in ['subject'+str(x) for x in SUBJECTS] and r['decision']=='retained' and not r['motion'].startswith('static')}
    calibrations={(r['actor_id'].split('/')[1],r['motion']) for r in rows if r['role']=='calibration' and r['decision']=='retained'}
    def guarded(z,name,mode='r',*args,**kwargs):
        filename=str(getattr(z,'filename',''))
        if filename.endswith('LabValidation_withoutVideos.zip') and mode=='r':
            member=name.filename if isinstance(name,zipfile.ZipInfo) else name
            p=member.split('/');ok=False;regression=os.environ.get('X4_OPENCAP_REGRESSION')=='1'
            if len(p)>=3 and p[0]=='LabValidation_withoutVideos' and re.fullmatch('subject[0-9]+',p[1]) and '..' not in p:
                subject=int(p[1][7:]);require_subject(subject,regression=regression);suffix='/'.join(p[2:])
                if subject in SUBJECTS and regression:
                    ok=suffix=='sessionMetadata.yaml' or (suffix.startswith('OpenSimData/Mocap/Model/') and suffix.endswith(('_scaled.osim','_setup_scale.xml')))
                    for sid,motion in dynamic:
                        if sid!=p[1]:continue
                        ok |= suffix in ('ForceData/'+motion+'_forces.mot','MarkerData/Mocap/'+motion+'.trc','OpenSimData/Mocap/IK/'+motion+'.mot','OpenSimData/Mocap/IK/'+motion+'_setup_ik.xml','OpenSimData/Mocap/ID/'+motion+'_setup_externalLoads.xml','OpenSimData/Mocap/ID/'+motion+'_setup_id.xml')
                if subject in SUBJECTS and ('/EMG/' in '/'+suffix or suffix.lower().endswith('.emg')):ok=True
                if regression:
                    ok |= any(sid==p[1] and suffix=='MarkerData/Mocap/'+motion+'.trc' for sid,motion in calibrations)
            if not ok:raise PermissionError('X5_uncompressed_member_denied_before_read')
            with (OUT/'logs'/('zip_members_'+str(os.getpid())+'.jsonl')).open('a') as log:
                log.write(json.dumps(dict(member=member,regression=regression,archive=filename))+'\n')
        return original(z,name,mode,*args,**kwargs)
    zipfile.ZipFile.open=guarded
