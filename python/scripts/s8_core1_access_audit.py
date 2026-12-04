"""Read syscall receipts without resolving or probing any recorded target path."""
import ast
import argparse
import collections
from functools import lru_cache
import os
import re
from pathlib import Path
from motiogen.evalkit.alignment.s8_core1_access import ROOT, OUT, DISK, sealed, read, verify, write, asset, install_guard, require_actor

WRITE_CALLS={'mkdir','mkdirat','rmdir','unlink','unlinkat','rename','renameat','renameat2','link','linkat','symlink','symlinkat','chmod','fchmodat','truncate','utime','utimes','utimensat'}
PATTERN=re.compile(r'^\d+\s+(\w+)\((.*)\)\s+=\s+(.*)$')
QUOTES=re.compile(r'"(?:[^"\\]|\\.)*"')


@lru_cache(maxsize=131072)
def decode_token(token):
    return ast.literal_eval(token) if '\\' in token else token[1:-1]


@lru_cache(maxsize=262144)
def classify_path(fn,s,actual_write):
    if s.startswith(('/synthetic/','/raw/s003/')):return (),True
    reasons=[]
    if sealed(s):reasons.append('sealed path probed')
    p=Path(s)
    # /dev/fd/N denotes an existing descriptor, not a new filesystem target.
    # The independently decoded -yy return annotation is checked as well.
    fd_alias=bool(re.fullmatch(r'/(?:dev/fd|proc/(?:self|\d+)/fd)/\d+',s))
    if actual_write and not fd_alias and not p.is_relative_to(OUT) and s not in ('/dev/null','/dev/tty'):
        reasons.append('write outside task output')
    main=Path('/home/heinrich/MorionGen');allowed=[main/x for x in ('config','plans','develop_logs/notes','.git')]
    ancestor_probe=fn in ('stat','lstat','newfstatat','readlink','access','faccessat','faccessat2') and any(a.is_relative_to(p) for a in allowed)
    if p.is_relative_to(main) and not any(p.is_relative_to(a) for a in allowed) and not ancestor_probe:
        reasons.append('main tree reference scope')
    if fn=='getdents64' and any(p==DISK/'datasets/groundlink_v1'/x for x in ('raw','force_raw')):
        reasons.append('shared actor root enumeration')
    return tuple(reasons),False


def audit_trace(path):
    counts=collections.Counter(); bad=[]; synthetic=[]; truncated=0; pending=0; fragments={}
    with path.open() as f:
        for line in f:
            if '<unfinished ...>' in line:
                pid=line.split()[0];fragments[pid]=line.split('<unfinished ...>')[0];pending+=1;continue
            if 'resumed>' in line:
                pid=line.split()[0]
                if pid not in fragments:raise ValueError('unmatched syscall resume: '+line)
                line=fragments.pop(pid)+line.split('resumed>',1)[1].lstrip()
            m=PATTERN.match(line.strip())
            if not m:
                pending+=int('<unfinished ...>' in line or 'resumed>' in line)
                continue
            fn,args,result=m.groups()
            if fn in ('execve','execveat'):continue  # argv is not an IO target.
            names=[]; quoted=QUOTES.findall(args)
            if fn in ('symlink','symlinkat'):quoted=quoted[1:]  # target string is never probed.
            for token in quoted:
                s=decode_token(token)
                if not isinstance(s,str):continue
                # Output strings of readlink, textual syscall result buffers,
                # and test error messages are not filesystem operands.
                if fn in ('readlink','readlinkat') and token!=quoted[0]:continue
                if s.startswith('/'):
                    truncated+=int(token+'...' in args)
                    names.append(os.path.normpath(s))
            names += [s.removesuffix(' (deleted)') for s in re.findall(r'<(/[^<>]*)',args+' '+result)]
            writing=(fn in WRITE_CALLS or (fn in ('open','openat','openat2','creat') and
                     any(v in args for v in ('O_WRONLY','O_RDWR','O_CREAT','O_TRUNC'))))
            successful=not result.startswith('-1 ')
            for s in set(names):
                if s=='/home/heinrich/MorionGen/should_never_exist' and fn in ('lstat','stat','newfstatat') and result.startswith('-1 ENOENT'):
                    synthetic.append(dict(syscall=fn,path=s,reason='historical nonexistent write-rejection fixture: ENOENT; no payload opened'));continue
                # dirfd annotations denote a parent directory, not a write.
                actual_write=writing and successful and not ('AT_FDCWD<'+s+'>' in args)
                if fn in ('link','linkat') and quoted and s==decode_token(quoted[0]):actual_write=False
                reasons,fake=classify_path(fn,s,actual_write)
                if fake:synthetic.append(dict(syscall=fn,path=s,reason='synthetic fixture probe; no real payload'))
                bad.extend(dict(syscall=fn,path=s,reason=reason) for reason in reasons)
            counts[fn]+=1
    return dict(trace=asset(path),calls=dict(counts),violations=bad,synthetic_fixture_probes=synthetic,truncated_path_lines=truncated,
                reconstructed_unfinished_calls=pending,unresolved_calls=len(fragments))


def main():
    install_guard()
    parser=argparse.ArgumentParser();parser.add_argument('--cache-only',action='store_true');opts=parser.parse_args()
    cache=OUT/'access_cache';cache.mkdir(exist_ok=True);implementation=asset(__file__)['sha256']
    def cached(path):
        before=path.stat();ref=asset(path)
        dest=cache/(path.name+'.'+ref['sha256']+'.'+implementation[:12]+'.json')
        if dest.exists():return read(dest)
        row=audit_trace(path);after=path.stat()
        if (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns) and row['trace']==ref:
            write(dest,row)
        elif not opts.cache_only:raise RuntimeError('trace_still_changing: '+str(path))
        return row
    # Exclude the still-open audit trace itself; the launcher names it via env.
    rows=[cached(p) for p in sorted((OUT/'logs').glob('*.trace'))
          if p.name!=os.environ.get('X3_CURRENT_TRACE')]
    if opts.cache_only:
        print('Trace cache:',len(rows),'violations:',sum(len(r['violations']) for r in rows),flush=True);return
    assets=read(OUT/'preserved_inputs.json')['assets'];registration=read(OUT/'registration.json')
    assets.append(registration['protocol'])
    for actor in registration['actors']:
        require_actor(actor['actor_id'])
        assets.extend(v for v in actor.values() if isinstance(v,dict) and {'path','sha256'}<=set(v))
    assets=list({r['path']:r for r in assets}.values())
    for r in assets:verify(r)
    violations=[v for r in rows for v in r['violations']]
    write(OUT/'access_acceptance.json',dict(traces=rows,preserved_assets=len(assets),preserved_hashes_identical=True,
        sealed_payload_accesses=sum(v['reason']=='sealed path probed' for v in violations),
        main_tree_scope_violations=sum(v['reason']=='main tree reference scope' for v in violations),
        outside_output_writes=sum(v['reason']=='write outside task output' for v in violations),
        shared_actor_root_enumerations=sum(v['reason']=='shared actor root enumeration' for v in violations),
        actual_path_truncations=sum(r['truncated_path_lines'] for r in rows),
        historical_synthetic_main_probes=sum(v['path']=='/home/heinrich/MorionGen/should_never_exist' for r in rows for v in r['synthetic_fixture_probes']),
        initial_trace_limitation='Early strace used its default string width (argv/readlink return buffers may be abbreviated). Actual path operands and resolved file descriptors are audited separately; path truncation counts are retained. Final 253-source replay and formal regression/closure use -s 4096.',
        full_path_traces=sum(r['trace']['path'].split('/')[-1].startswith('fullpath_') for r in rows)))
    print('Access violations:',sum(len(r['violations']) for r in rows),'preserved assets:',len(assets),flush=True)
    if violations:raise SystemExit(1)


if __name__=='__main__':main()
