"""Preserved X5 syscall reconstruction plus PID-specific Track A D-only audit.

Only worker classification is added; source/evaluation parents in the same
strace remain distinct. No recorded path is probed to classify its contents.
"""
import collections
import os
from pathlib import Path
import re
from s9_load_access_audit import PATTERN,QUOTES,decode_token,WRITE_CALLS
from motiogen.evalkit.alignment.kx2a_access import ROOT,OUT,DISK,asset

# Supplied by the phase-aware access auditor.
classify_path=None


def audit_trace(path):
    fit_pids=set(); seen_fit_pids=set()
    produced_arrays=collections.defaultdict(set)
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
                    fit_pids.discard(pid)
                    if any(t.endswith('/kx2a_k2.py') for t in tokens) and 'worker' in tokens:
                        fit_pids.add(pid);seen_fit_pids.add(pid)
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
                if pid in fit_pids and not fake and fn in ('open','openat','openat2') and Path(s).suffix in ('.npz','.npy'):
                    if actual_write and re.fullmatch(re.escape(str(OUT))+r'/fits/[BC]/w[0-9]{3}_[a-z]+/trajectory\.npz',s):
                        produced_arrays[pid].add(s)
                    if not actual_write:
                        # The frozen worker hashes its own just-written result
                        # after solving. This is distinct from an input read;
                        # only a preceding successful write by this PID grants it.
                        allowed=bool(re.fullmatch(re.escape(str(OUT))+r'/exports/w[0-9]{3}_[a-z]+/D_canonical\.npz',s)) or s in produced_arrays[pid]
                        if not allowed:reasons=(*reasons,'fit process non-D array read')
                if regression_c2 and s==str(DISK/'datasets/grand_challenge_kneeloads_v1/files/2.DataforSecondCompetition-latest.zip') and not actual_write:
                    regression_exceptions.append(dict(syscall=fn,path=s,reason='explicitly restored historical first-source regression sample; no formal C2 restoration'));reasons=tuple(r for r in reasons if r!='sealed path probed')
                if fake:synthetic.append(dict(syscall=fn,path=s,reason='synthetic fixture probe; no real payload'))
                bad.extend(dict(syscall=fn,path=s,reason=reason) for reason in reasons)
            counts[fn]+=1
    return dict(trace=asset(path),D_only_worker_pids=sorted(seen_fit_pids),worker_created_arrays_hashed={k:sorted(v) for k,v in produced_arrays.items()},regression_exceptions=regression_exceptions,calls=dict(counts),violations=bad,synthetic_fixture_probes=synthetic,git_revision_disambiguations=git_disambiguations,truncated_path_lines=truncated,
                reconstructed_unfinished_calls=pending,unresolved_calls=len(fragments))
