"""Task-local process boundary and calibration capabilities.

The Python guard is paired with a whole-process strace audit by the launcher.
No denied pathname is resolved, inventoried, or opened to build the denylist.
"""
from pathlib import Path
import json
import os
import re
import stat
import sys

ROOT = Path(__file__).resolve().parents[5]
OUT = Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_protocol_d_v2')
PILOTS = ('han/s006', 'bvh/AirplaneRiveting/S01', 'andy/2274')
HAN = ('han/s001', 'han/s002', 'han/s004', 'han/s006')


def forbidden(path):
    s = os.fsdecode(path)
    return bool(s == '/home/heinrich/MorionGen' or s.startswith('/home/heinrich/MorionGen/')
        or re.search(r'(?i)(grouvel|laas|(?:^|/)(?:test_)?m[23]_|20261202_m2_m3_upper_validation)', s)
        or 'Television_AssemblyPackaging' in s
        or re.search(r'(?i)(?:^|[/_])(s003|s005|s007)(?:[/_.]|$)', s)
        or re.search(r'(?:andy[/_]+|Participant_)(541|5535|9266|9875|5124|909|2193|8524)(?:\D|$)', s)
        or ('5319' in s and 'S2T2' in s)
        or re.search(r'(?i)/benchmark(?:/|_).*(?:heldout|test|tasks|rows|baseline)', s))


def dev_actors():
    # This manifest is metadata, never a request to follow its other references.
    d = json.loads((ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json').read_text())
    actors = tuple(r['actor'] for r in d['models']['M_K_dev'])
    if len(actors) != 16 or len(set(actors)) != 16:
        raise PermissionError('invalid_frozen_Dev_roster')
    return HAN + actors


def require_actor(actor, *, phase='phase0'):
    allowed = PILOTS if phase == 'phase0' else dev_actors()
    if actor not in allowed:
        raise PermissionError('actor_not_authorized_before_path_resolution')
    return actor.replace('/', '__')


def install_guard(log):
    log = os.path.abspath(log)
    original = {k: getattr(os, k) for k in ('stat', 'lstat', 'listdir', 'scandir', 'readlink')}
    busy = False
    events = {'denied': [], 'opens': 0}

    def deny(s, reason):
        events['denied'].append({'path': s, 'reason': reason})
        raise PermissionError(reason + ': ' + s)

    def resolve(s):
        pending = os.path.abspath(s).split('/'); resolved = '/'; links = 0
        while pending:
            part = pending.pop(0)
            if part in ('', '.'): continue
            if part == '..': resolved = os.path.dirname(resolved); continue
            candidate = os.path.join(resolved, part)
            if forbidden(candidate): deny(candidate, 'forbidden_before_metadata')
            try: mode = original['lstat'](candidate).st_mode
            except (FileNotFoundError, NotADirectoryError): resolved = candidate; continue
            if stat.S_ISLNK(mode):
                target = original['readlink'](candidate)
                expanded = os.path.join(target if os.path.isabs(target) else os.path.join(resolved, target), *pending)
                if forbidden(expanded): deny(expanded, 'forbidden_symlink_before_target_metadata')
                links += 1
                if links > 40: raise OSError('symlink_loop')
                pending = expanded.split('/'); resolved = '/'
            else: resolved = candidate
        return resolved

    def check(path, writing=False, listing=False):
        nonlocal busy
        if busy or not isinstance(path, (str, bytes, os.PathLike)): return
        s = os.path.abspath(os.fsdecode(path))
        if forbidden(s): deny(s, 'forbidden_before_resolution')
        busy = True
        try: p = resolve(s)
        finally: busy = False
        if writing and p != '/dev/null' and not (p == str(OUT) or p.startswith(str(OUT) + '/')):
            deny(p, 'writes_outside_task_output')
        if listing and re.search(r'/datasets/[^/]+/(?:raw|force_raw)$', p):
            deny(p, 'shared_actor_root_inventory')
        return p

    def hook(event, args):
        nonlocal busy
        if busy: return
        if event == 'open':
            mode, flags = args[1], args[2] or 0
            writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
            p = check(args[0], writing=writing)
            if p and p != log:
                events['opens'] += 1
                busy = True
                try:
                    with open(log, 'a') as h:
                        h.write(json.dumps({'path': p, 'writing': bool(writing)}) + '\n')
                finally: busy = False
        elif event in ('os.listdir', 'os.scandir'): check(args[0], listing=True)
        elif event in ('os.mkdir', 'os.remove', 'os.rmdir', 'os.chmod'): check(args[0], writing=True)
        elif event in ('os.rename', 'os.link', 'os.symlink'):
            check(args[0]); check(args[1], writing=True)

    sys.addaudithook(hook)
    for name in original:
        def wrapped(path, *args, _name=name, **kwargs):
            check(path, listing=_name in ('listdir', 'scandir'))
            return original[_name](path, *args, **kwargs)
        setattr(os, name, wrapped)
    return events


def validate_calibration(actor, records, expected):
    require_actor(actor, phase='dev')
    count = 3 if actor.startswith('han/') else 2
    if len(records) != count or len(set(expected)) != count or {r['motion_id'] for r in records} != set(expected):
        raise PermissionError('exact_registered_calibration_subset_required')
    if any(r['actor_id'] != actor or r['role'] != 'calibration' for r in records):
        raise PermissionError('noncalibration_data_cannot_fit')
