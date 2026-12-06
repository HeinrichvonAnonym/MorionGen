"""Run one authorized batch under a delegated, memory-limited systemd user service."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys

from kineload.evaluation import (
    FULL_MANIFEST, FULL_OUT, MANIFEST, OUT, SMOKE_IDS, SMOKE_MANIFEST,
    SMOKE_OUT, configuration, manifest,
)
from kineload.runtime import THREAD_ENV
from kineload.runner import run


def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)


def group():
    return Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::",1)[1].lstrip("/")


def prepare_group():
    parent=group()
    limits={name:(parent/name).read_text().strip() for name in ("memory.high","memory.max","memory.swap.max")}
    if list(limits.values()) != [str(16<<30),str(18<<30),"0"]:
        raise RuntimeError(f"unexpected batch limits {limits}")
    control=parent/"controller"
    control.mkdir()
    (control/"cgroup.procs").write_text("0")
    (parent/"cgroup.subtree_control").write_text("+memory")
    return parent,limits


def clip_worker(args):
    if args.smoke and args.clip not in SMOKE_IDS:
        raise PermissionError("clip outside six-method smoke")
    cgroup=Path(args.group)
    if cgroup.parent != group().parent or cgroup.name != args.clip:
        raise RuntimeError("clip cgroup belongs to another batch")
    (cgroup/"cgroup.procs").write_text("0")
    token=dict(manifest=str(MANIFEST), sha256=args.sha256,id=args.clip,attempt=args.attempt)
    doc=manifest(token["manifest"],token["sha256"])
    if MANIFEST == FULL_MANIFEST:
        method = doc["clips"][args.clip]["method"]
        for number, methods in enumerate(doc["batches"], start=1):
            if method in methods:
                break
            marker = json.loads((OUT/f"batch_{number}_complete.json").read_text())
            if marker["manifest"] != args.sha256 or marker["methods"] != methods:
                raise RuntimeError(f"invalid prior batch marker {number}")
    cfg=configuration(doc,token)
    run(cfg,OUT/"runs"/args.clip/args.attempt)


def has_receipt(clip_id, sha):
    p=OUT/"checkpoints"/(clip_id+".json")
    if not p.exists():
        return False
    rec=json.loads(p.read_text())
    if rec["clip_id"] != clip_id or not re.fullmatch(r"[0-9]{3}", rec["attempt"]):
        raise ValueError(f"invalid checkpoint identity {clip_id}")
    run_dir = OUT/"runs"/clip_id/rec["attempt"]
    ledger=run_dir/"run_ledger.json"
    if rec["manifest"]!=sha or hashlib.sha256(ledger.read_bytes()).hexdigest()!=rec["ledger_sha256"]:
        raise ValueError(f"checkpoint drift {clip_id}")
    if MANIFEST == FULL_MANIFEST:
        actual = hashlib.sha256((run_dir/"trace_reconciliation.json").read_bytes()).hexdigest()
        if actual != rec["trace_reconciliation_sha256"]:
            raise ValueError(f"trace receipt drift {clip_id}")
    return True


def mode_args():
    if MANIFEST == FULL_MANIFEST:
        return ["--full"]
    if MANIFEST == SMOKE_MANIFEST:
        return ["--smoke"]
    return []


def verify_trace_exit(trace, require_zero):
    with trace.open("rb") as f:
        head = f.readline()
        m_root = re.match(rb"^(\d+)\s+", head)
        root_pid = m_root.group(1) if m_root else None
        size = trace.stat().st_size
        f.seek(max(0, size - 4096))
        tail = f.read().rstrip()
    terminal = re.search(rb"\+\+\+ (?:exited with \d+|killed by [^+]+) \+\+\+$", tail)
    if not terminal:
        raise RuntimeError(f"incomplete or unsuccessful native process {trace}")
    if not require_zero:
        return
    # bwrap's internal namespace-setup child is reaped by the kernel with SIGKILL
    # after the root bwrap process and Python worker exit 0; allow that race only
    # when the root PID exited 0 and no process exited non-zero or died to another signal.
    root_ok = False
    for ln in tail.splitlines():
        m_exit = re.match(rb"^(\d+)\s+\+\+\+ exited with (\d+) \+\+\+$", ln)
        if m_exit:
            if m_exit.group(2) != b"0":
                raise RuntimeError(f"incomplete or unsuccessful native process {trace}")
            if root_pid and m_exit.group(1) == root_pid:
                root_ok = True
            continue
        m_kill = re.match(rb"^(\d+)\s+\+\+\+ killed by ([^+]+) \+\+\+$", ln)
        if m_kill:
            if m_kill.group(2).strip() != b"SIGKILL" or (root_pid and m_kill.group(1) == root_pid):
                raise RuntimeError(f"incomplete or unsuccessful native process {trace}")
    if not root_ok:
        raise RuntimeError(f"incomplete or unsuccessful native process {trace}")


def finalize_attempt(clip_id, attempt, dest, sha, peak_bytes, cgroup, parent_max):
    data=(dest/"run_ledger.json").read_bytes()
    ledger=json.loads(data)
    audit=json.loads((dest/"access_audit.json").read_text())
    if not audit["passed"]:
        raise RuntimeError(f"access receipt failed {clip_id}")
    jobs=list((dest/"jobs").glob("*.json"))
    jobs=[p for p in jobs if not p.name.endswith(".result.json")]
    if not jobs or len(jobs)!=audit["trace_files"]:
        raise RuntimeError(f"incomplete trace cover {clip_id}")
    for job in jobs:
        trace=dest/"logs"/(job.stem+".trace")
        verify_trace_exit(trace, require_zero=(MANIFEST != SMOKE_MANIFEST))
    failed=[(k,v.get("reason")) for k,v in {**ledger["stages"],**ledger["modules"]}.items() if v["status"]=="failed"]
    if failed and MANIFEST != SMOKE_MANIFEST:
        raise RuntimeError(f"stage failure for review {clip_id}: {failed}")
    trace_receipt = {}
    if MANIFEST == FULL_MANIFEST:
        from audit_six_methods import audit_attempt
        result = audit_attempt(manifest(str(MANIFEST),sha),clip_id,dest)
        record = dest/"trace_reconciliation.json"
        save(record,result)
        trace_receipt["trace_reconciliation_sha256"] = hashlib.sha256(record.read_bytes()).hexdigest()
        if result["forbidden_opens"]:
            raise RuntimeError(f"trace reconciliation failed {clip_id}")
    save(OUT/"checkpoints"/(clip_id+".json"),dict(attempt=attempt,manifest=sha,ledger_sha256=hashlib.sha256(data).hexdigest(),
         clip_id=clip_id,**trace_receipt,**({"failed_stages":failed} if MANIFEST==SMOKE_MANIFEST else {}),trace_files=audit["trace_files"],peak_bytes=int(peak_bytes),
         cgroup=str(cgroup),parent_max=str(parent_max)))
    print("checkpoint",clip_id,flush=True)


def one(clip_id,parent,sha):
    if has_receipt(clip_id,sha):
        return
    base=OUT/"runs"/clip_id
    base.mkdir(parents=True,exist_ok=True)
    attempts = sorted(p for p in base.iterdir() if p.name.isdigit())
    for prior in attempts:
        for path in (prior / "jobs").glob("*.result.json"):
            if path.name.endswith("_prepare.result.json"):
                continue
            if json.loads(path.read_bytes()).get("status") != "failed":
                raise RuntimeError(
                    f"{clip_id} already has a scientific receipt at {path}. "
                    "Recover its checkpoint or resume the unfinished stages before dispatch."
                )
    num = max((int(p.name) for p in attempts), default=0) + 1
    attempt=f"{num:03d}"
    leaf=parent/clip_id
    leaf.mkdir()
    (leaf/"memory.max").write_text("6000000000")
    (leaf/"memory.swap.max").write_text("0")
    log=OUT/"logs"/f"{clip_id}-{attempt}.log"
    log.parent.mkdir(exist_ok=True)
    try:
        with log.open("x") as f:
            r=subprocess.run([sys.executable,"-B",__file__,"--sha256",sha,"--clip",clip_id,
                              "--attempt",attempt,"--group",str(leaf), *mode_args()],stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:
            raise RuntimeError(f"clip supervisor failed {clip_id} (see {log})")
        dest=base/attempt
        finalize_attempt(
            clip_id, attempt, dest, sha,
            peak_bytes=int((leaf/"memory.peak").read_text()),
            cgroup=str(leaf),
            parent_max=(parent/"memory.max").read_text().strip(),
        )
    finally:
        if (leaf/"cgroup.procs").read_text().strip()=="":
            leaf.rmdir()


def batch(number, sha, doc, parent, limits):
    for prior in doc["batches"][:number-1]:
        if any(not has_receipt(k,sha) for k,c in doc["clips"].items() if c["method"] in prior):
            raise RuntimeError("earlier batch incomplete")
    methods=doc["batches"][number-1]
    ids=[k for m in methods for k,c in doc["clips"].items() if c["method"]==m and not has_receipt(k,sha)]
    print(f"batch {number}: {len(ids)} clips pending", flush=True)
    save(OUT/f"batch_{number}_resources.json",dict(parent=str(parent),limits=limits,workers=10,threads=THREAD_ENV))
    # Submit at most ten clips. On a boundary failure, no new work is dispatched.
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        pending=set()
        it=iter(ids)
        while True:
            while len(pending)<10:
                k=next(it,None)
                if k is None:break
                pending.add(pool.submit(one,k,parent,sha))
            if not pending:break
            done,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:f.result()
    expected = [k for k,c in doc["clips"].items() if c["method"] in methods]
    if not all(has_receipt(k,sha) for k in expected):
        raise RuntimeError(f"batch {number} checkpoints incomplete")
    save(OUT/f"batch_{number}_complete.json",dict(manifest=sha,methods=methods,
              clips=sum(doc["methods"][m] for m in methods),peak_bytes=int((parent/"memory.peak").read_text())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--full",action="store_true",help="run all four registered v2 batches in sequence")
    p.add_argument("--sha256",required=True)
    p.add_argument("--batch",type=int,choices=range(1,5))
    p.add_argument("--clip");p.add_argument("--attempt");p.add_argument("--group")
    p.add_argument("--recover-checkpoint",help="audit and write checkpoint for an already-completed clip attempt without rerunning")
    args=p.parse_args()
    if args.smoke:
        MANIFEST, OUT = SMOKE_MANIFEST, SMOKE_OUT
        if args.batch not in (None, 1):
            p.error("smoke permits a single group")
        args.batch = 1
        manifest(str(MANIFEST), args.sha256)
        OUT.mkdir(exist_ok=True)
    elif args.full:
        MANIFEST, OUT = FULL_MANIFEST, FULL_OUT
        manifest(str(MANIFEST), args.sha256)
        OUT.mkdir(exist_ok=True)
    if args.recover_checkpoint:
        clip_id = args.recover_checkpoint
        attempt = args.attempt or "001"
        dest = OUT / "runs" / clip_id / attempt
        ledger = json.loads((dest / "run_ledger.json").read_bytes())
        doc = manifest(str(MANIFEST), args.sha256)
        method = doc["clips"][clip_id]["method"]
        bnum = next(i + 1 for i, ms in enumerate(doc["batches"]) if method in ms)
        bres = json.loads((OUT / f"batch_{bnum}_resources.json").read_text())
        finalize_attempt(
            clip_id, attempt, dest, args.sha256,
            peak_bytes=int(ledger["runtime"]["memory_peak_bytes"]),
            cgroup=str(Path(bres["parent"]) / clip_id),
            parent_max=str(bres["limits"]["memory.max"]),
        )
    elif args.clip:
        clip_worker(args)
    else:
        if not args.batch and not args.full:
            p.error("choose a batch")
        doc=manifest(str(MANIFEST),args.sha256)
        numbers=[args.batch] if args.batch else range(1,len(doc["batches"])+1)
        with (OUT/"batch.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            parent, limits=prepare_group()
            for number in numbers:
                batch(number,args.sha256,doc,parent,limits)
