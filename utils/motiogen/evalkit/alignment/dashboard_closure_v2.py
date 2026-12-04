"""Metadata-only extension of the existing coalesced closure dashboard.

The historical source/actor readers are never invoked. References inside the
manifest are displayed, not followed; full asset verification is an offline job.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
from threading import Lock, RLock
from .dashboard_closure import ClosureDashboard
from .core.kx1_freeze import digest, checked_bytes, validate_manifest, validate_protocol, verified_metrics


class FreezeDashboard(ClosureDashboard):
    def __init__(self, root, config, trusted_config_sha256=None):
        self.root = Path(os.path.abspath(root))
        self.config = Path(os.path.abspath(config))
        relative = str(self.config.relative_to(self.root))
        self._validate_relative(relative)
        if trusted_config_sha256 is None:
            # Trust committed bytes, never a digest supplied by the mutable file.
            raw = subprocess.check_output(['git','cat-file','blob','HEAD:'+relative],cwd=self.root)
            trusted_config_sha256 = digest(raw)
        self.config_ref = dict(repo_path=relative,sha256=trusted_config_sha256)
        self.lock = RLock()
        self._refresh_lock = Lock()
        self._refresh_future = None
        self.links = {}

    @staticmethod
    def _validate_relative(value):
        p = PurePosixPath(value)
        if (p.is_absolute() or '..' in p.parts or p.suffix != '.json'
                or not (str(p).startswith('config/evalkit_osim_alignment_v1/')
                        or str(p).startswith('develop_logs/notes/'))):
            raise ValueError('dashboard_metadata_allowlist_before_IO')
        return p

    def _bytes(self, ref):
        rel = self._validate_relative(ref['repo_path'])
        # Reject every symlink before traversing it; no stat/open of its target.
        target = self.root
        for part in rel.parts:
            target = target / part
            if stat.S_ISLNK(target.lstat().st_mode):
                raise ValueError('dashboard_symlink_rejected_before_target')
        with target.open('rb') as f:
            return f.read()

    def _read_snapshot(self):
        with self.lock:
            self.links = {}  # A failed refresh cannot serve old verified links.
            links = {}
            def load(ref):
                raw = checked_bytes(ref,self._bytes)
                key = digest(ref['repo_path'].encode())[:24]
                links[key] = dict(ref)
                link = dict(label=ref['repo_path'],url='/evidence/'+key,sha256=ref['sha256'])
                return json.loads(raw),link
            cfg,_ = load(self.config_ref)
            if cfg['schema'] != 'dashboard-closure-v2':
                raise ValueError('dashboard_schema')
            m,ml = load(cfg['manifest']); validate_manifest(m)
            p,pl = load(cfg['protocol']); validate_protocol(p)
            if cfg['protocol'] != m['KX2_protocol']:
                raise ValueError('protocol_manifest_binding_changed')
            summaries = {k:load(v)[0] for k,v in cfg['summaries'].items()}
            assets = {a['id']:a for a in m['assets']}
            for stage in m['stages']:
                ref = assets[stage['display_evidence']]
                if ref['repo_path'].endswith('.json') and cfg['summaries'].get(stage['id']) != dict(repo_path=ref['repo_path'],sha256=ref['sha256']):
                    raise ValueError('summary_manifest_binding_changed')
            metrics = verified_metrics(m,summaries)
            acceptance = None
            if cfg.get('acceptance'):
                acceptance,al = load(cfg['acceptance'])
                if acceptance['freeze_manifest_sha256'] != cfg['manifest']['sha256']:
                    raise ValueError('acceptance_manifest_binding_changed')
                a=acceptance['access']
                if any(a[k] != 0 for k in ('sealed_payload_accesses','production_raw_payload_accesses','main_tree_scope_violations','outside_output_writes','shared_actor_root_enumerations','actual_path_truncations','unresolved_syscalls')):
                    raise ValueError('acceptance_audit_failed')
            titles=[('A_BVH','BVH',16,16),('A_Andy','Andy',10,9),('A_OpenCap','OpenCap',7,6),('A_Han','Han',7,7),('A_GC','Grand Challenge 下肢',6,5)]
            sources=[]
            for sid,title,total,passed in titles:
                stage=next(s for s in m['stages'] if s['id']==sid)
                sources.append(dict(id=sid,title=title,kind='metadata',state='available',actors=[],
                    counts=dict(registered=total,admitted=passed,excluded=0,retained=total,mapped=total,numeric_evaluated=0),
                    detail=stage['label'],remaining='历史 scoped A；当前仅核验摘要；不读取演员数据、不晋级全局资格',evidence=[ml]))
            now=datetime.now(timezone.utc).isoformat()
            baselines=[dict(method=method,title=method,actor='position2' if method in ('motionlcm','omnicontrol') else 'rotation6',
                numeric_passed=False,historical_scoped_binding_passed=True,
                remaining='冻结退化定义；Benchmark 留出任务行继续封存。六旋转原生读法；两位置工效 excluded。',
                evidence=[pl]) for method in p['tracks']['A']['degradation_methods']]
            data=dict(schema='closure-dashboard-v2',generated_at=now,latest_evidence_at=None,
                sources=sources,baselines=baselines,jobs=[],gate=dict(status='not_passed',required=0,passed=0,deferred=0,k2_0_allowed=False,
                    error='开发/确认证据已冻结；完整盲测资格未授予'),
                full_chain_freeze=dict(verified=True,manifest_sha256=cfg['manifest']['sha256'],
                    stages=m['stages'],metrics=metrics,claims=m['claims'],kernels=m['kernels'],
                    KX1='COMPLETE' if acceptance else 'METADATA_VERIFIED_AUDIT_PENDING',
                    KX2='SEALED · 0 READS',seal_scope='KX1 本轮；历史 Phase A metadata exposure 已披露',
                    execution_authorized=False,force_eligible=False,X_qualified=False,
                    evidence=[ml,pl]+([al] if acceptance else []),
                    blind_counts=dict(K_heldout=9,Han_KX_test=3,Benchmark='SEALED_AFTER_KX2'),
                    metadata_only=True,raw_payload_reads=0))
            self.links = links
            return data

    def evidence(self, key):
        # Revalidate the complete trust chain, including same-size/mtime edits.
        self.snapshot()
        with self.lock:
            if key not in self.links:
                raise ValueError('unregistered_evidence')
            return checked_bytes(self.links[key],self._bytes)
