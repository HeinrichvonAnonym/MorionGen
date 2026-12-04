"""Closed-trace audit; textual target classification never probes a target."""
import argparse
import hashlib
import re
from functools import lru_cache
import s8_core2a_v2_access_audit as parser
from x_tipping_access import *
import x_tipping_access as policy

@lru_cache(maxsize=262144)
def classify(fn,s,writing,regression=False):
    if s.startswith(('/synthetic/','/raw/s003/')):return (),True
    p=Path(s);reasons=[]
    # A linked worktree necessarily reads shared Git metadata for git show.
    # This is not permission to read a single main-worktree content file.
    git_metadata=p.is_relative_to(Path('/home/heinrich/MorionGen/.git'))
    git_ancestor=p==Path('/home/heinrich/MorionGen') and fn in ('stat','lstat','newfstatat','readlink') and not writing
    ancestor=fn in ('stat','lstat','newfstatat','readlink','access','faccessat','faccessat2') and base.han_index_ancestor(s)
    denied=policy.regression_sealed(s) if regression else sealed(s)
    if denied and not ancestor and not git_metadata and not git_ancestor:reasons.append('sealed_or_main_content_probe')
    alias=bool(re.fullmatch(r'/(?:dev/fd|proc/(?:self|\d+)/fd)/\d+',s))
    if writing and not alias and not p.is_relative_to(OUT) and s not in ('/dev/null','/dev/tty'):reasons.append('write_outside_output')
    if fn=='getdents64' and p.is_relative_to(DISK/'datasets'):reasons.append('raw_dataset_enumeration')
    return tuple(reasons),False

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',action='store_true');p.add_argument('--name',default='access_acceptance.json');a=p.parse_args()
    if not re.fullmatch(r'access_acceptance(?:_[a-z0-9]+)?\.json',a.name):raise ValueError('receipt_name')
    parser.OUT=OUT
    manifest=read(ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json')
    policy.REGRESSION_METADATA.update(str(ROOT/r['repo_path']) for r in manifest['assets'] if r.get('repo_path','').startswith('develop_logs/notes/'))
    os.environ['X5_GC_REGRESSION']='1'  # Used only by the regression classifier.
    cache=OUT/'access_cache';cache.mkdir(exist_ok=True);rows=[]
    policy_hash=hashlib.sha256((asset(__file__)['sha256']+asset(parser.__file__)['sha256']+asset(policy.__file__)['sha256']).encode()).hexdigest()[:16]
    for path in sorted((OUT/'logs').glob('*.trace')):
        if path.name==os.environ.get('X4_CURRENT_TRACE'):continue
        before=asset(path);dest=cache/(path.name+'.'+before['sha256']+'.'+policy_hash+'.json')
        if dest.exists():r=read(dest)
        else:
            regression=False
            with path.open() as f:
                for line in f:
                    if 'execve(' in line and 'run_x_tipping_dev.sh' in line:
                        regression='"--regression"' in line and 'x_tipping_restore_regression.py' in line;break
            parser.classify_path=lambda fn,s,w:classify(fn,s,w,regression)
            r=parser.audit_trace(path);r['mode']='historical_regression' if regression else 'dev_only'
            if asset(path)!=before:
                if a.checkpoint:continue
                raise ValueError('trace_not_closed')
            write(dest,r)
        rows.append(r)
    bad=[v for r in rows for v in r['violations']]
    if a.checkpoint:
        print('CLOSED traces',len(rows),'violations',len(bad),bad[:15],flush=True);return
    reg=read(OUT/'registration.json')
    # Include the two source ledgers as well as their registered payload/code
    # bindings. These hashes were captured before the injection run.
    preserved={ref['path']:ref for ref in [*reg['inputs'],reg['source'],reg['panel']]}
    for ref in preserved.values():verify(ref)
    for ref in read(OUT/'injection_implementation_v2.json')['code']:verify(ref)
    git_ancestor_probes=0
    for row in rows:
        with Path(row['trace']['path']).open() as f:
            git_ancestor_probes+=sum('newfstatat(' in line and '"/home/heinrich/MorionGen"' in line for line in f)
    result=dict(trace_count=len(rows),traces=rows,total_violations=len(bad),preserved_inputs=len(preserved),registered_bindings=len(reg['inputs']),hashes_unchanged=True,truncated=sum(r['truncated_path_lines'] for r in rows),unresolved=sum(r['unresolved_calls'] for r in rows),attempts_filtered_out=0,shared_git_ancestor_metadata_probes=git_ancestor_probes,scope='All closed production, test and readout processes plus children; current auditor excluded until subsequent closing pass. Code edits and requested Git commit are authorized development operations, outside compute write scope. Shared Git metadata and its root directory traversal may be read for git show; no main worktree content open, enumeration or write is allowed. Ancestor metadata probes are disclosed separately, never described as zero.')
    write(OUT/a.name,result);print({k:v for k,v in result.items() if k!='traces'},bad[:10],flush=True)
    if bad or result['truncated'] or result['unresolved']:raise SystemExit(1)

if __name__=='__main__':main()
