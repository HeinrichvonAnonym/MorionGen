"""Read syscall receipts without resolving or probing any recorded target path."""
import ast
import argparse
import collections
from functools import lru_cache
import os
import re
from pathlib import Path
from motiogen.evalkit.alignment.s9_load_access import ROOT, OUT, DISK, sealed, external_locked, han_index_ancestor, read, verify, write, asset, install_guard, require_actor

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
    han_parent_metadata=fn in ('stat','lstat','newfstatat','readlink','access','faccessat','faccessat2') and han_index_ancestor(s)
    if external_locked(s) and not han_parent_metadata:reasons.append('external locked payload probed')
    elif sealed(s) and not han_parent_metadata:reasons.append('sealed path probed')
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
    if fn=='getdents64' and (p==DISK/'datasets' or any(p==DISK/'datasets/groundlink_v1'/x for x in ('raw','force_raw'))):
        reasons.append('shared actor root enumeration')
    return tuple(reasons),False


def audit_trace(path):
    counts=collections.Counter(); bad=[]; synthetic=[]; truncated=0; pending=0; fragments={}; cwd={}
    git_show_args={};git_disambiguations=[];regression_exceptions=[]
    # User explicitly restored the unchanged historical six-source test.
    # Only its separate original-SHA C2 first-sample restoration command is exempt.
    regression_c2=any('execve(' in line and 's9_load_restore_gc.py' in line and '--regression' in line for line in path.open())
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
            pid=line.split()[0]
            fn,args,result=m.groups()
            if fn in ('execve','execveat'):
                tokens=[decode_token(t) for t in QUOTES.findall(args)]
                if result=='0':
                    git_show_args.pop(pid,None)
                    if tokens[:3]==['/usr/bin/git','git','show']:
                        git_show_args[pid]=[t for t in tokens[3:] if re.fullmatch(r'[0-9a-f]{40}:config/evalkit_osim_alignment_v1/[A-Za-z0-9_]+\.json',t)]
                continue  # argv itself is not an IO target.
            names=[]; operands=[]; quoted=QUOTES.findall(args)
            if fn in ('symlink','symlinkat'):quoted=quoted[1:]  # target string is never probed.
            for token in quoted:
                s=decode_token(token)
                if not isinstance(s,str):continue
                # Output strings of readlink, textual syscall result buffers,
                # and test error messages are not filesystem operands.
                if fn in ('readlink','readlinkat') and token!=quoted[0]:continue
                if fn=='getcwd':
                    if s.startswith('/'):cwd[pid]=s
                    continue
                if not s.startswith('/'):
                    prefix=args[:args.index(token)]
                    bases=re.findall(r'<(/[^<>]*)',prefix)
                    base=bases[-1] if bases else cwd.get(pid,str(OUT))
                    s=os.path.join(base,s)
                truncated+=int(token+'...' in args)
                names.append(os.path.normpath(s));operands.append(os.path.normpath(s))
            if fn=='chdir' and operands and result=='0':cwd[pid]=operands[0]
            names += [s.removesuffix(' (deleted)') for s in re.findall(r'<(/[^<>]*)',args+' '+result)]
            if fn=='fchdir' and names and result=='0':cwd[pid]=names[0]
            writing=(fn in WRITE_CALLS or (fn in ('open','openat','openat2','creat') and
                     any(v in args for v in ('O_WRONLY','O_RDWR','O_CREAT','O_TRUNC'))))
            successful=not result.startswith('-1 ')
            for s in set(names):
                # Git disambiguates revision:path against literal filenames.
                # Only a proven git-show config argument and ENOENT metadata
                # qualify; an open, existing file, or data path never does.
                if fn in ('stat','lstat','newfstatat') and result.startswith('-1 ENOENT') and any(
                        s==str(root/arg) for arg in git_show_args.get(pid,())
                        for root in (ROOT,Path('/home/heinrich/MorionGen-k5-actor-prior'))):
                    git_disambiguations.append(dict(pid=pid,syscall=fn,path=s,result=result));continue
                # dirfd annotations denote a parent directory, not a write.
                directory_annotation=('<'+s+'>' in args) and s not in operands
                actual_write=writing and successful and not directory_annotation
                if fn in ('link','linkat') and operands and s==operands[0]:actual_write=False
                reasons,fake=classify_path(fn,s,actual_write)
                if regression_c2 and s==str(DISK/'datasets/grand_challenge_kneeloads_v1/files/2.DataforSecondCompetition-latest.zip') and not actual_write:
                    regression_exceptions.append(dict(syscall=fn,path=s,reason='explicitly restored historical first-source regression sample; no formal C2 restoration'));reasons=tuple(r for r in reasons if r!='sealed path probed')
                if fake:synthetic.append(dict(syscall=fn,path=s,reason='synthetic fixture probe; no real payload'))
                bad.extend(dict(syscall=fn,path=s,reason=reason) for reason in reasons)
            counts[fn]+=1
    return dict(trace=asset(path),regression_exceptions=regression_exceptions,calls=dict(counts),violations=bad,synthetic_fixture_probes=synthetic,git_revision_disambiguations=git_disambiguations,truncated_path_lines=truncated,
                reconstructed_unfinished_calls=pending,unresolved_calls=len(fragments))


def main():
    install_guard()
    parser=argparse.ArgumentParser();parser.add_argument('--cache-only',action='store_true');parser.add_argument('--receipt',default='access_acceptance.json');opts=parser.parse_args()
    if not re.fullmatch(r'access_acceptance(?:_final)?\.json',opts.receipt):raise ValueError('audit_receipt_name')
    cache=OUT/'access_cache';cache.mkdir(exist_ok=True);implementation=asset(__file__)['sha256']+asset(ROOT/'utils/motiogen/evalkit/alignment/s9_load_access.py')['sha256'][:12]
    def cached(path):
        before=path.stat();ref=asset(path)
        dest=cache/(path.name+'.'+ref['sha256']+'.'+implementation[:12]+implementation[-12:]+'.json')
        if dest.exists():return read(dest)
        row=audit_trace(path);after=path.stat()
        if (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns) and row['trace']==ref:
            write(dest,row)
        elif not opts.cache_only:raise RuntimeError('trace_still_changing: '+str(path))
        return row
    # Exclude the still-open audit trace itself; the launcher names it via env.
    rows=[cached(p) for p in sorted((OUT/'logs').glob('*.trace'))
          if p.name!=os.environ.get('X4_CURRENT_TRACE')]
    if opts.cache_only:
        print('Trace cache:',len(rows),'violations:',sum(len(r['violations']) for r in rows),flush=True);return
    assets=read(OUT/'input_manifest_v2.json')['assets']
    for p in (OUT/'protocol/antialias_addendum.json',ROOT/'config/evalkit_osim_alignment_v1/s9_load_antialias_protocol_v1.json'):
        if p.exists():assets.append(asset(p))
    if (OUT/'protocol/antialias_implementation.json').exists():
        assets+=read(OUT/'protocol/antialias_implementation.json')['sources']
        assets.append(asset(OUT/'protocol/antialias_implementation.json'))
    if (OUT/'gc/per_trial_plate_geometry.json').exists():
        assets+=read(OUT/'gc/per_trial_plate_geometry.json')['archives']
        assets.append(asset(OUT/'gc/per_trial_plate_geometry.json'))
        assets.append(asset(OUT/'gc/plate_assignment_consistency.json'))
    assets=list({r['path']:r for r in assets}.values())
    for r in assets:verify(r)
    result_assets=read(OUT/'result_manifest.json')['assets'] if (OUT/'result_manifest.json').exists() else []
    for r in result_assets:verify(r)
    violations=[v for r in rows for v in r['violations']]
    write(OUT/opts.receipt,dict(traces=rows,preserved_assets=len(assets),preserved_hashes_identical=True,
        result_assets=len(result_assets),result_hashes_identical=True,
        external_locked_payload_accesses=sum(v['reason']=='external locked payload probed' for v in violations),
        sealed_payload_accesses=sum(v['reason']=='sealed path probed' for v in violations),
        main_tree_scope_violations=sum(v['reason']=='main tree reference scope' for v in violations),
        outside_output_writes=sum(v['reason']=='write outside task output' for v in violations),
        shared_actor_root_enumerations=sum(v['reason']=='shared actor root enumeration' for v in violations),
        actual_path_truncations=sum(r['truncated_path_lines'] for r in rows),
        unresolved_syscalls=sum(r['unresolved_calls'] for r in rows),
        git_revision_path_disambiguations=sum(len(r['git_revision_disambiguations']) for r in rows),
        historical_synthetic_main_probes=sum(v['path']=='/home/heinrich/MorionGen/should_never_exist' for r in rows for v in r['synthetic_fixture_probes']),
        initial_trace_limitation='All X5 production, pilot and regression traces use -f -s 4096 -yy; relative file operands are resolved textually from dirfd annotations or tracked working directories, without probing logged target paths.',
        full_path_traces=sum(r['trace']['path'].split('/')[-1].startswith('fullpath_') for r in rows)))
    print('Access violations:',sum(len(r['violations']) for r in rows),'preserved assets:',len(assets),flush=True)
    if violations or any(r['truncated_path_lines'] or r['unresolved_calls'] for r in rows):raise SystemExit(1)


if __name__=='__main__':main()
