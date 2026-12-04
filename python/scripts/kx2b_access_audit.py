"""KX1 audit adapter for the preserved X5 full-path syscall parser.

All attempts in this output root are retained, including failed runs. The X5
installed-log incident remains historical, outside this new run's denominator.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import kx2b_trace as parser
from motiogen.evalkit.alignment.kx2b_access import (
    ROOT,OUT,DISK,ACTORS,AUTH_SHA,SIGNED,asset,read,write,permanently_sealed,path_actor,require_runtime)
from motiogen.evalkit.alignment.kx1_access import raw_payload
from motiogen.evalkit.alignment import kx2b_access as access_policy, kx1_access as parent_policy, s9_load_access as source_policy
APPROVED=set()
ANCESTORS=set()
SOURCE_ANCESTORS={str(p) for actor in ACTORS for p in (DISK/'datasets/groundlink_v1/raw'/actor.split('/')[1]).parents if p.is_relative_to(DISK/'datasets')}
from motiogen.evalkit.alignment.s9_load_access import han_index_ancestor


@lru_cache(maxsize=262144)
def classify(mode,fn,s,actual_write):
    if s.startswith(('/synthetic/','/raw/s003/')):
        return (),True
    p=Path(s);reasons=[]
    ancestor=fn in ('stat','lstat','newfstatat','readlink','access','faccessat','faccessat2') and han_index_ancestor(s)
    source_traversal=fn in ('stat','lstat','newfstatat','readlink','access','faccessat','faccessat2') and s in SOURCE_ANCESTORS
    if permanently_sealed(s) and not ancestor:
        reasons.append('sealed path probed')
    if mode=='production' and not p.is_relative_to(OUT) and raw_payload(s) and not ancestor and not source_traversal and path_actor(s) not in ACTORS and s not in APPROVED and s not in ANCESTORS:
        reasons.append('production raw payload probed')
    alias=bool(re.fullmatch(r'/(?:dev/fd|proc/(?:self|\d+)/fd)/\d+',s))
    if actual_write and not alias and not p.is_relative_to(OUT) and s not in ('/dev/null','/dev/tty'):
        reasons.append('write outside task output')
    main=Path('/home/heinrich/MorionGen')
    allowed=[main/x for x in ('config','plans','develop_logs/notes','.git')]
    traversal=fn in ('stat','lstat','newfstatat','readlink','access','faccessat','faccessat2') and any(x.is_relative_to(p) for x in allowed)
    if p.is_relative_to(main) and not any(p.is_relative_to(x) for x in allowed) and not traversal:
        reasons.append('main tree reference scope')
    if fn=='getdents64' and (p==DISK/'datasets' or any(p==DISK/'datasets/groundlink_v1'/x for x in ('raw','force_raw'))):
        reasons.append('shared actor root enumeration')
    return tuple(reasons),False


def audit_trace(path):
    # Regression permission is proven from the traced launcher argv, not the
    # environment of the auditor. No exception for a production command.
    regression=any('execve(' in line and 'run_kx2b.sh' in line and '"--regression"' in line for line in path.open())
    mode='regression' if regression else 'production'
    parser.OUT=OUT
    parser.classify_path=lambda fn,s,w:classify(mode,fn,s,w)
    result=parser.audit_trace(path)
    result['mode']=mode
    return result


def main():
    require_runtime()
    def refs(value):
        if isinstance(value,dict):
            if 'path' in value and 'sha256' in value:
                APPROVED.add(value['path']);ANCESTORS.update(str(p) for p in Path(value['path']).parents)
            else:
                for v in value.values():refs(v)
        elif isinstance(value,list):
            for v in value:refs(v)
    registration=read(OUT/'registration.json');refs(registration)
    ap=argparse.ArgumentParser();ap.add_argument('--receipt',default='access_acceptance.json');ap.add_argument('--checkpoint',action='store_true');a=ap.parse_args()
    if not re.fullmatch(r'access_acceptance(?:_[a-z0-9]+)?\.json',a.receipt):raise ValueError('receipt_name')
    cache=OUT/'access_cache';cache.mkdir(exist_ok=True)
    policy_assets=[asset(p) for p in (__file__,parser.__file__,access_policy.__file__,parent_policy.__file__,source_policy.__file__)]
    implementation=hashlib.sha256(''.join(r['sha256'] for r in policy_assets).encode()).hexdigest()
    rows=[]
    for path in sorted((OUT/'logs').glob('*.trace')):
        if path.name==os.environ.get('X4_CURRENT_TRACE'):continue
        before=asset(path); dest=cache/(path.name+'.'+before['sha256']+'.'+implementation[:12]+'.json')
        if dest.exists():r=read(dest)
        else:
            r=audit_trace(path)
            if asset(path)!=before:
                if a.checkpoint:continue
                raise ValueError('trace_still_changing')
            write(dest,r)
        rows.append(r)
    violations=[v for r in rows for v in r['violations']]
    member_counts={a['actor_id']:0 for a in registration['actors'] if a['actor_id'].startswith('bvh/')}
    admitted={a['actor_id']:{m['motion_id'] for m in a['motions']} for a in registration['actors']}
    member_log=OUT/'logs/bvh_member_access.jsonl'
    if member_log.exists():
        for line in member_log.open():
            row=json.loads(line);actor=row['actor'];member=row['member']
            if actor not in member_counts or member not in admitted[actor] or row['mode']!='r':
                violations.append(dict(reason='unregistered archive member',actor=actor,member=member))
            else:member_counts[actor]+=1
    startup=[];startup_log=OUT/'logs/startup_verification.jsonl'
    if startup_log.exists():
        expected=read(OUT/'protocol/frozen_preflight.json')['asset_set_sha256']
        for line in startup_log.open():
            row=json.loads(line);startup.append(row)
            if row['verified_assets']!=946 or row['asset_set_sha256']!=expected or row['authorization_sha256']!=AUTH_SHA or row['signed_hashes']!=SIGNED:
                violations.append(dict(reason='startup frozen verification mismatch',pid=row['pid']))
    result=dict(schema='kx2b-access-acceptance-v1',traces=rows,trace_count=len(rows),
        policy_implementation=policy_assets,cache_implementation_sha256=implementation,
        authorized_source_ancestor_metadata_paths=sorted(SOURCE_ANCESTORS),ancestor_directory_enumeration_authorized=False,
        sealed_payload_accesses=sum(v['reason']=='sealed path probed' for v in violations),
        production_raw_payload_accesses=sum(v['reason']=='production raw payload probed' for v in violations),
        main_tree_scope_violations=sum(v['reason']=='main tree reference scope' for v in violations),
        outside_output_writes=sum(v['reason']=='write outside task output' for v in violations),
        shared_actor_root_enumerations=sum(v['reason']=='shared actor root enumeration' for v in violations),
        actual_path_truncations=sum(r['truncated_path_lines'] for r in rows),unresolved_syscalls=sum(r['unresolved_calls'] for r in rows),
        fit_reference_reads=sum(v['reason']=='fit process non-D array read' for v in violations),
        fitted_worker_processes=sum(len(r.get('D_only_worker_pids',[])) for r in rows),
        worker_created_array_count=sum(len(v) for r in rows for v in r.get('worker_created_arrays_hashed',{}).values()),
        admitted_BVH_member_opens=member_counts,
        additional_full_946_startup_verifications=len(startup),
        total_violations=len(violations),attempts_filtered_out=0,
        audit_scope='All completed KX2-B traces, including failed attempts; current auditor trace closed and audited on next pass. Authorized source edits and Git commit are development operations outside computational launcher.',
        source_actors=list(ACTORS),Track_B_opened=True)
    if a.checkpoint:
        print('Partial cache only (not acceptance):',len(rows),'traces;',len(violations),'violations',flush=True)
        if violations:print(json.dumps(violations[:15],ensure_ascii=False),flush=True)
        return
    write(OUT/a.receipt,result)
    print(json.dumps({k:v for k,v in result.items() if k!='traces'},ensure_ascii=False),flush=True)
    if violations:
        print(json.dumps(violations[:15],ensure_ascii=False),flush=True)
    if violations or result['actual_path_truncations'] or result['unresolved_syscalls']:raise SystemExit(1)


if __name__=='__main__':main()
