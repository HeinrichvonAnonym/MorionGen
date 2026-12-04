"""Read-only current-run evidence for the existing dashboard cards."""
from .dashboard import Dashboard,actor_row
from datetime import datetime, timezone
import hashlib
import json
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
from threading import Lock
from .core.handoff_contract import authorize_source, load_contract, load_actor, request_actor, HandoffRejected
from .core._io import read, verify_asset
from .core.pilot_access import sealed_path
from .core.certification import validate_representation_certificate, validate_a_certificate
from .core.development_projection_v3 import request_v3_actor, verify_final_receipt
from .core.continuity_projection_v3_1 import request_v3_1_actor, verify_final_receipt as verify_v3_1_receipt
from .core.continuity_projection_v3_2 import request_v3_2_actor, verify_final_receipt as verify_v3_2_receipt
from .core.continuity_projection_v3_3 import request_v3_3_actor, verify_final_receipt as verify_v3_3_receipt


class HandoffEvidenceReader:
    """Two explicitly configured read-only roots; never rewrite old receipts.

    This stays inside the existing dashboard compatibility island. It is not a
    new core dependency. Pinned bytes are rehashed on every read, including when
    size/mtime are unchanged, so refresh cannot retain a tampered qualification.
    """
    def __init__(self, root, source, run_relative, external_run_root=None, frozen_run_roots=()):
        self.root = Path(root).resolve()
        self.source = Path(source).resolve()
        self.run_relative = run_relative
        self.external_run_root = Path(external_run_root).resolve() if external_run_root else None
        self.frozen_run_roots=tuple(Path(p).resolve() for p in frozen_run_roots)
        self.allowed_roots = (self.root, self.source) + ((self.external_run_root,) if self.external_run_root else ()) + self.frozen_run_roots
        self.links = {}
        self.link_digests = {}

    def read(self, value):
        ref = value if isinstance(value, dict) else None
        path = Path(ref['path'] if ref else value)
        if not path.is_absolute():
            historical = str(path).startswith('develop_logs/test_runs/') and not str(path).startswith(self.run_relative+'/')
            path = (self.source if historical else self.root)/path
        # Some compatibility readers explicitly prefix their own root.
        if path.is_relative_to(self.root):
            relative = str(path.relative_to(self.root))
            if (ref is None and not path.exists() and relative.startswith('develop_logs/test_runs/')
                    and not relative.startswith(self.run_relative+'/')):
                path = self.source/relative
        path = path.resolve()
        if not any(path.is_relative_to(r) for r in self.allowed_roots):
            raise ValueError('Evidence is outside the explicitly registered roots')
        raw = path.read_bytes(); digest = hashlib.sha256(raw).hexdigest()
        if ref and digest != ref['sha256']:
            raise ValueError('Frozen evidence identity changed: '+str(path))
        key = hashlib.sha256(str(path).encode()).hexdigest()[:24]
        self.links[key] = path
        self.link_digests[key] = digest
        label = (str(path.relative_to(self.root)) if path.is_relative_to(self.root)
                 else 'frozen/'+str(path.relative_to(self.source)) if path.is_relative_to(self.source)
                 else 'external/'+str(path.relative_to(self.external_run_root)) if self.external_run_root and path.is_relative_to(self.external_run_root)
                 else next('frozen-run/'+str(i)+'/'+str(path.relative_to(p)) for i,p in enumerate(self.frozen_run_roots) if path.is_relative_to(p)))
        return json.loads(raw), {'label': label, 'url': '/evidence/'+key, 'sha256': digest,
            'modified_at': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}


class ClosureDashboard(Dashboard):
    def __init__(self, root, config):
        super().__init__(root, config)
        self._refresh_lock = Lock()
        self._refresh_future = None
        cfg = json.loads(Path(config).read_text())
        if cfg.get('handoff'):
            spec = cfg['handoff']
            self.reader = HandoffEvidenceReader(root, spec['frozen_evidence_root'], spec['run_relative'],spec.get('external_run_root'),spec.get('frozen_run_roots',()))
        self.phase_a_reader = HandoffEvidenceReader(root, cfg['handoff']['frozen_evidence_root'],
            cfg['handoff']['run_relative'], frozen_run_roots=cfg.get('unified_phase_a', {}).get('external_roots', ()))

    def evidence(self,key):
        with self.lock:
            cfg=json.loads(Path(self.config).read_text())
            reader=self.reader if key in self.reader.links else self.phase_a_reader
            path=reader.links.get(key)
            if path is None or path.suffix not in ('.json','.md','.log'):raise FileNotFoundError(key)
            if cfg.get('development_pilot'):
                contract=load_contract(cfg['handoff']['contract'])
                if sealed_path(contract,path):raise ValueError('heldout_test_sealed')
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=reader.link_digests[key]:
                raise ValueError('Evidence changed since the displayed snapshot')
            return raw

    def _handoff(self, data, spec):
        contract_ref = spec['contract']
        contract = load_contract(contract_ref)
        _, link = self.reader.read(contract_ref)
        actors = []
        for row in contract['allowlist']:
            admission = authorize_source(contract_ref, row['source_id'], row['actor_id'], row['motions'][0])
            reason = 'target_not_ready'; ready = False
            try:
                load_actor(admission, actor_version='v1', solver_config=spec['solver_identity'])
                ready = True; reason = None
            except HandoffRejected as exc:
                if exc.reason != 'target_not_ready':
                    raise
            actors.append({'source_id': row['source_id'], 'actor_id': row['actor_id'],
                'k2_0_scoped_allowed': True, 'retained_motions': row['motions'],
                'quarantined_motions': row['quarantined_motions'],
                'target_model_ready': ready, 'target_reason': reason})
        index, baseline_link = self.reader.read(spec['baseline_index'])
        rows = {r['method']: r for r in index['methods']}
        if set(rows) != {r['method'] for r in data['baselines']} or len(rows) != 8:
            raise ValueError('Eight baseline bindings required')
        for b in data['baselines']:
            r = rows[b['method']]
            if not r['passed'] or not r['certificate']:
                b.update(scoped_binding_passed=False, remaining='绑定门禁失败；保留失败账本')
                continue
            c = validate_representation_certificate(r['certificate'])
            _, cl = self.reader.read(r['certificate'])
            b.update(scoped_binding_passed=True, scoped_binding_scope=c['scope'],
                scoped_ROM_scope=c['ROM_binding_scope'], scoped_disclosures=c['disclosures'],
                remaining='演员目标投影与K拟合尚未运行；无惯性、力学或骨内解剖真值资格。')
            if b['method'] in ('motionlcm', 'omnicontrol'):
                b['remaining']='RIC与6D编码旋转分开；颈、腕、解剖轴向旋转不可观测；不授予full-SE3或实际姿态ROM资格。'
            if b['method']=='dart':
                b['remaining']='独立点与参数FK差39.53 mm，保持双通道；目标演员投影尚未运行。'
            b['evidence'] = [cl]+b['evidence']
        by_actor = {(r['source_id'], r['actor_id']): r for r in actors}
        denied = {(r['source_id'], r['actor_id']): r['reason'] for r in contract['denied_actors']}
        for source in data['sources']:
            for a in source['actors']:
                aid = ('bvh/'+a['actor_id']) if source['id']=='collaborate_bvh' else a['actor_id']
                row = by_actor.get((source['id'], aid))
                a['k2_0_scoped_allowed'] = row is not None
                a['target_model_ready'] = bool(row and row['target_model_ready'])
                a['handoff_reason'] = (row['target_reason'] if row else
                                      denied.get((source['id'], aid), 'uncertified_source_or_actor'))
            if source['id'] in ('andy_optical', 'collaborate_bvh'):
                source['remaining'] += ' 已发证保留动作获得K2.0来源准入；目标模型仍未投影。'
        data['handoff'] = {'status': 'source_admission_ready', 'contract': link,
            'source_admitted_count': len(actors), 'target_ready_count': sum(r['target_model_ready'] for r in actors),
            'baseline_scoped_passed': sum(r['passed'] for r in rows.values()),
            'actors': actors, 'denied_actors': contract['denied_actors'],
            'A_qualified': False, 'k2_0_allowed': False}
        data['jobs'].insert(0, {'title': 'A→K交接契约与八基线绑定', 'state': 'completed',
            'message': 'BVH 16 + Andy 9 获作用域来源准入；目标模型0份就绪，投影与拟合尚未运行。',
            'completed': sum(r['passed'] for r in rows.values()), 'total': 8, 'unit': '项限定范围表示绑定',
            'evidence': baseline_link, 'admission_effect': '两层门禁独立；全局A、K及动力学资格保持关闭。'})

    def snapshot(self):
        """Join overlapping reads only; every subsequent refresh rehashes anew.

        Multiple open tabs must not queue identical minute-long validations.
        A flight shares both success and failure, and never outlives its caller.
        Each HTTP handler receives its own result before adding page metadata.
        """
        with self._refresh_lock:
            future = self._refresh_future
            leader = future is None
            if leader:
                future = self._refresh_future = Future()
        if not leader:
            return deepcopy(future.result())
        try:
            result = self._read_snapshot()
            future.set_result(result)
            return deepcopy(result)
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._refresh_lock:
                self._refresh_future = None

    def _read_snapshot(self):
        with self.lock:
            cfg,_=self.reader.read(self.config)
            live_policy=self.root/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v1.json'
            if live_policy.exists() and json.loads(live_policy.read_text()).get('partition_policy',{}).get('phase')=='development':
                if not cfg.get('development_pilot') or not cfg.get('handoff'):
                    raise ValueError('Development dashboard requires sealed pilot evidence; historical roster fallback prohibited')
            if cfg.get('development_pilot'):
                return self._pilot_snapshot(cfg)
            data=super().snapshot();cfg,_=self.reader.read(self.config)
            spec=cfg['current_closure'];base=self.root/spec['base']
            reg,_=self.reader.read(base/'andy_full_v3/registration.json')
            prepared,pl=self.reader.read(base/'andy_full_v3/prepared_index.json')
            status,sl=self.reader.read(base/'andy_full_v3/progress.json')
            done=195 if status['state']=='completed' else reg['completed_records_reused']+status.get('completed',0)
            if status['state']=='completed':message='13 人／195 条运行完成；光学工程阈值与来源处置等待审阅，未签发通过证书。'
            elif status['state']=='failed':message='当前批次失败：'+status.get('error','未知原因')+'；原结果和分母保留。'
            else:message=f'当前完整批次：已完成 {done}/195 条；17 段 PiG 固定模型，因果 100 ms＋120 次预算＋源长异常掩码。'
            job={'title':'Andy 光学 · 全 13 人／195 条固定模型扩跑','state':status['state'],'message':message,
                'completed':done,'total':195,'unit':'条原始 motion','evidence':sl,'updated_at':sl['modified_at'],
                'admission_effect':'不自动除名、不拆 session、不设工程阈值；A 与 k2_0 均未开放。'}
            source=next(s for s in data['sources'] if s['id']=='andy_optical');actors=[]
            for a in sorted(prepared['actors'],key=lambda x:x['actor_id']):
                prep,evidence=self.reader.read(a['prepared']);rows=[]
                for i,row in enumerate(prep['records']):
                    newer=base/'andy_full_v3'/a['actor_id'].replace('/','_')/f'record_{i:02d}/result.json'
                    older=base/'andy_full_v2'/a['actor_id'].replace('/','_')/f'record_{i:02d}/result.json'
                    p=newer if newer.exists() else older
                    if p.exists():r,_=self.reader.read(p);rows.append(r)
                validation=[r for r in rows if r['role']!='calibration']
                o={'model_family':'andy_PiG_tracking_17','phase':'completed_diagnostics' if len(rows)==15 else 'running',
                    'completed_records':len(rows),'original_records':15,'validation_records':len(validation),
                    'modeled_marker_count':42,'evidence':evidence,'regions':{},
                    'evaluated_frames':sum(r['frames'] for r in validation),
                    'reliable_reconstruction_samples':sum(r['counts']['new_42_retained'] for r in validation),
                    'numerical_failure_frames':sum(r['status_counts'].get('0',0) for r in validation)}
                if validation:
                    o['worst_record_whole_body_p95_m']=max(r['fit_errors_m']['p95'] for r in validation)
                    o['regions']={b:max(r['regions_m'][b]['p95'] for r in validation if r['regions_m'][b]['p95'] is not None)
                        for b in ('Head','Thorax','Pelvis','LForearm','RForearm','LFoot','RFoot')}
                summary=base/'andy_distributions_v3'/(a['actor_id'].replace('/','_')+'.json')
                if summary.exists():
                    sr,evidence=self.reader.read(summary);o['evidence']=evidence;v=sr['noncalibration_only']['fit_errors_m']
                    o['whole_body']={k+'_m':v[k] for k in ('p50','p95','p99')}
                    o['pooled_regions']={b:{'p95_m':sr['regions'][b]['noncalibration_errors_m']['p95']} for b in o['regions']}
                    o['all_records']={k:sr[k] for k in ('motions','frames','counts','converged_frames',
                        'converged_fraction','numerical_budget_failure_frames','no_observation_frames','fit_errors_m')}
                    o['all_record_regions']={b:sr['regions'][b]['fit_errors_m'] for b in o['regions']}
                actor=actor_row(a['actor_id'],'retained_pending_admission','osim',None)
                actor.update(articulated_optical=o,motions={'original':15,'kept':15,'excluded':0,'pending':0},evidence=evidence)
                actor['admission_label']='源处置待审'
                actor['current_stage']={'label':'全 15 条运行完成 · 工程验收待审' if len(rows)==15 else f'本轮运行 {len(rows)}/15 条',
                    'state':'pending_review' if len(rows)==15 else 'running','version':'andy_full_v3 / andy_distributions_v3',
                    'updated_at':evidence['modified_at'],'evidence_sha256':evidence['sha256']}
                actor['issues']=[f'本轮 andy_full_v3：{len(rows)}/15 条；源处置与工程阈值待审。',
                    '原两条标定动作、一人一个冻结模型；修复值不进标定与评分。',
                    f"当前全动作数值收敛 {sum(r['converged_frames'] for r in rows)}/{sum(r['frames'] for r in rows)} 帧；无观测 {sum(r['empty_observation_frames'] for r in rows)} 帧，保留总分母。"]
                tags=[r['reason'] for r in reg['config']['known_layout_anomalies'] if r['actor']==a['actor_id']]
                if tags:actor['issues'].append('已登记源布局标记（仅分层报告）：'+'；'.join(tags))
                actors.append(actor)
            source.update(actors=actors,detail=f'13 个 17 段固定 OSIM 已建立并完成公共特征数值检查；全员 IK {done}/195 条。',
                remaining='等待完整分布审阅后决定源异常处置与工程阈值；不自动签发光学 A。',
                counts={'registered':13,'admitted':0,'excluded':0,'retained':13,'mapped':13,'numeric_passed':0,'numeric_evaluated':0},
                motions={'original':195,'kept':195,'excluded':0,'pending':0})
            source['evidence']=[pl,sl]+source['evidence']
            if spec.get('optical_certificates'):
                ci,cl=self.reader.read(spec['optical_certificates'])
                disposition,_=self.reader.read(ci['source_disposition'])
                decisions={d['actor_id']:d for d in disposition['actors']}
                current={r['actor_id']:r for r in ci['actors']}
                for a in source['actors']:
                    r=current[a['actor_id']];d=decisions[a['actor_id']];e,el=self.reader.read(r['evaluation'])
                    passed=False;link=el
                    if r.get('certificate'):
                        cert,link=self.reader.read(r['certificate']);gate,_=self.reader.read(r['gate'])
                        if cert['binding']['actor_id']!=a['actor_id'] or gate['object']!=cert['binding']:
                            raise ValueError('Optical dashboard certificate identity mismatch')
                        passed=bool(r['passed'] and gate['passed'] and cert['status']=='passed')
                    if passed!=(r['status']=='PASS'):raise ValueError('Optical dashboard gate/status mismatch')
                    excluded=r['status']=='EXCLUDED';all_scope=e['scopes']['original_all' if excluded else 'retained_all']
                    val=e['scopes']['original_noncalibration' if excluded else 'retained_noncalibration']
                    o=a['articulated_optical'];o.update(scoped_acceptance=r['status'],all_records=all_scope,
                        original_all_records=e['scopes']['original_all'],noncalibration=val,
                        validation_records=val['motions'],evidence=link,
                        whole_body={k+'_m':val['fit_errors_m'][k] for k in ('p50','p95','p99')},
                        all_record_regions=all_scope['regions_m'],
                        pooled_regions={b:{'p95_m':v['p95']} for b,v in val['regions_m'].items()},
                        reliable_reconstruction_samples=val['fit_errors_m']['n'],evaluated_frames=val['frames'],
                        numerical_failure_frames=val['numerical_budget_failure_frames'])
                    numeric=None
                    if not excluded:
                        sv,_=self.reader.read(e['binding']['source_validation'])
                        kept=[self.reader.read(ref)[0] for ref in sv['retained_records']]
                        kept_val=[v for v in kept if v['role']!='calibration']
                        o['worst_record_whole_body_p95_m']=max(v['fit_errors_m']['p95'] for v in kept_val)
                        o['regions']={b:max(v['regions_m'][b]['p95'] for v in kept_val if v['regions_m'][b]['p95'] is not None)
                            for b in all_scope['regions_m']}
                        numeric=all(e['check_statuses'][k] for k in ('frozen_model_and_source_scope','native_FK_all_frames',
                            'signed_axes_zero_known_states_and_perturbations','approved_ROM_asset_and_observability'))
                    # Original runs remain readable; only the currently retained scope is qualified.
                    a.update(admission='exclude' if excluded else 'admit' if passed else 'retained_pending_admission',
                        admission_label='来源除名' if excluded else '保留 · scoped A 通过' if passed else '保留 · FAIL / unqualified',
                        mapping='excluded' if excluded else 'osim',numeric_passed=numeric,
                        A_status='passed_scoped_certificate' if passed else 'not_certified',evidence=link,
                        motions={'original':15,'kept':len(d['retained_motions']),'excluded':15-len(d['retained_motions']),'pending':0})
                    a['current_stage']={'label':'限定范围光学 A 证书通过' if passed else '来源除名 · 零光学资格' if excluded else '统一工程门禁 FAIL',
                        'state':'passed_scoped' if passed else 'not_passed','version':'optical_public_binding_acceptance_v1 / Step 1b',
                        'updated_at':link['modified_at'],'evidence_sha256':link['sha256']}
                    a['issues']=[d['reason'],'原始13人/195条永久保留；全局 A_qualified=false / k2_0_allowed=false。']
                    if not excluded:
                        a['issues']+=['隔离动作：'+', '.join(d['quarantined_motions'])] if d['quarantined_motions'] else []
                        a['issues']+=['失败项：'+', '.join(e['failures'])] if e['failures'] else []
                        a['issues']+=e['disclosures']['source_findings']
                        a['issues'] += [f"披露 {t['scope']} · {t['region']} {t['metric'].upper()} {t['value_m']*1000:.3f} mm" for t in e['disclosures']['threshold_triggers']]
                        n=e['numerical'];a['issues'].append(f"公式最大误差 {n['formula_max_error_deg']:.3e}°；全帧原生 FK 回读 {n['native_FK_max_m']:.3e} m；无惯性/力学/骨内真值资格。")
                source.update(detail=f"原始13人/195条；除名3人，保留10人/149条；限定范围光学 A 证书 {ci['passed_actors']}/10。",
                    remaining='5124 保留但工程 FAIL；5319/S2T2 隔离，左大腿线索与各触发项显式披露；全局 A / k2_0 未开放。',
                    eligibility_summary=f"除名 3 · 保留 10 · scoped 通过 {ci['passed_actors']} · 保留未获资格 {ci['failed_retained_actors']}",
                    counts={'registered':13,'admitted':ci['passed_actors'],'excluded':3,'retained':10,'mapped':10,
                        'numeric_passed':sum(a['numeric_passed'] is True for a in source['actors']),
                        'numeric_evaluated':10,'retained_unqualified':ci['failed_retained_actors']},
                    motions={'original':195,'kept':149,'excluded':46,'pending':0})
                source['evidence']=[cl]+source['evidence']
                job={'title':'Andy 光学 · Step 1b scoped A','state':'completed','message':source['detail'],
                    'completed':10,'total':10,'unit':'位保留演员已评估','evidence':cl,'updated_at':cl['modified_at'],
                    'admission_effect':'3位来源除名；5319/S2T2隔离；5124不除名、不发通过证书；全局A与k2_0未开放。'}
            bi,bl=self.reader.read(base/'bvh_certificates_v1/index.json');bvh=next(s for s in data['sources'] if s['id']=='collaborate_bvh')
            certificates={r['actor_id']:r for r in bi['actors']}
            bvh['detail']='保留 16 人：运动学表征与已声明公共 ROM 绑定门禁 16/16；未授予惯性、力学或骨内解剖真值。'
            bvh['remaining']='动作逐帧 ROM 合法性独立管理；全局 A 与 k2_0 仍未开放。';bvh['evidence']=[bl]+bvh['evidence']
            for actor in bvh['actors']:
                key='bvh/'+actor['actor_id'];r=certificates.get(key)
                if r:
                    certificate,link=self.reader.read(r['certificate']);gate,_=self.reader.read(r['gate'])
                    if certificate['binding']['actor_id']!=key or gate['object']['actor_id']!=key:
                        raise ValueError('BVH dashboard certificate actor identity mismatch: '+key)
                    passed=bool(r['passed'] and gate['passed'] and certificate['status']=='passed'
                        and certificate['kinematic_representation_qualified'] and certificate['available_ROM_binding_qualified'])
                    actor['evidence']=link
                    actor['current_stage']={'label':'运动学表征与已声明 ROM 绑定通过' if passed else '本轮证书门禁未通过',
                        'state':'passed_scoped' if passed else 'not_passed','version':'bvh_certificates_v1',
                        'updated_at':link['modified_at'],'evidence_sha256':link['sha256']}
                    actor['issues']=['运动学表征＋已声明 ROM 绑定证书门禁通过；不代表所有动作均在 ROM 内。' if passed else '本轮证书或门禁未通过，不授予本轮资格。',
                        f"公共公式最大误差 {r['formula_max_error_deg']:.3e}°；inertia_verified / force_eligible / anatomical_bone_truth 均为 false。"]
            data['jobs']=[job,{'title':'BVH · 16 位保留演员证书收口','state':'completed','message':bvh['detail'],
                'completed':16,'total':16,'unit':'位演员','evidence':bl,'updated_at':bl['modified_at']}]+data['jobs']
            data['latest_evidence_at']=max(sl['modified_at'],bl['modified_at'],data['latest_evidence_at'] or '')
            data['gate']['k2_0_allowed']=False
            data['gate']['A_qualified']=False
            data['gate']['status']='not_passed'
            data['A_qualified']=False
            data['k2_0_allowed']=False
            if spec.get('optical_certificates'):
                data['latest_evidence_at']=max(cl['modified_at'],data['latest_evidence_at'])
            if cfg.get('handoff'):
                self._handoff(data, cfg['handoff'])
            return data

    def _phase_a_snapshot(self, cfg):
        """Read already-issued optical certificates; no IK or source decoding."""
        spec = cfg['unified_phase_a']
        expected = {'opencap_optical': (6, 7), 'han_optical': (7, 7),
                    'grand_challenge_optical': (5, 6)}
        if set(spec['sources']) != set(expected) or tuple(map(lambda p: Path(p).resolve(), spec['external_roots'])) != self.phase_a_reader.frozen_run_roots:
            raise ValueError('Unified Phase A sources or evidence roots changed')
        read_link = self.phase_a_reader.read
        false_flags = ('A_qualified', 'k2_0_allowed', 'inertia_verified', 'force_eligible', 'anatomical_bone_truth')
        result = {}
        for source_id, (passed_count, total) in expected.items():
            entry = spec['sources'][source_id]
            if (entry['expected_pass'], entry['expected_total']) != (passed_count, total):
                raise ValueError('Reviewed scoped A denominator changed')
            summary, summary_link = read_link(entry['summary'])
            _, manifest_link = read_link(summary['external_manifest'])
            if any(summary.get(flag) is not False for flag in false_flags):
                raise ValueError('Unauthorized Phase A global qualification')
            exclusions = []; partitions = {}; source_links = [summary_link, manifest_link]
            if source_id == 'opencap_optical':
                previous, old_link = read_link(entry['previous_index'])
                rows = [r for r in previous['actors'] if r['actor_id'] != summary['actor_id']] + [summary]
                disposition, disposition_link = read_link(summary['source_disposition'])
                exclusions = [a for a in disposition['actors'] if a['excluded_actor']]
                if len(exclusions) != 3 or not any(r['actor_id'] == 'opencap/subject11' and 'squatsAsym1' in r['quarantined_motions'] for r in disposition['actors']):
                    raise ValueError('OpenCap reviewed source disposition changed')
                # Every inherited gate is pinned by the subject11 closure.
                if {r['result']['gate']['sha256'] for r in rows if r is not summary} != {r['sha256'] for r in summary['other_actor_gates_unchanged']}:
                    raise ValueError('OpenCap inherited gate identity changed')
                source_links += [old_link, disposition_link]
                detail = '14 段表面运动学与公共 ROM 公式；117 条保留记录。'
                disclosure = 'subject2 诚实 FAIL；3 除名；subject11/squatsAsym1 与既有 subject4 单条隔离保留。无头簇/独立手段；骨盆尾部披露不因 PASS 消失。'
            elif source_id == 'han_optical':
                rows = summary['actors']
                partitions = {r['actor_id']: group for group, rs in summary['coverage'].items() for r in rs}
                if sorted(map(len, summary['coverage'].values())) != [3, 4] or len(partitions) != 7:
                    raise ValueError('Han coverage changed')
                detail = 'v2.1：4 KX-dev + 3 KX-test 全持证；403 条，89 主点双口径。'
                disclosure = '既有 KX-test 已在 Phase A 开发暴露，不是盲测；与 K 的 9 位封存演员分开。95 点/6 监测点、手部与稀疏肩带限制保留；未新增 han17 投影适配器。'
            else:
                rows = summary['actors']
                additional, additional_link = read_link(summary['additional_disclosures'])
                source_links.append(additional_link)
                if summary['kinematic_PASS_knee_positive_overlap'] != 136 or sum(r['scopes']['retained_all']['motions'] for r in rows if r['result']['passed']) != 172:
                    raise ValueError('Grand Challenge scope/pair denominator changed')
                detail = '下肢 7 段：5/6 PASS，覆盖 172 条 / 136 条膝载荷正重叠候选。'
                disclosure = '第 2 届开头 184 帧全无观测，诚实 FAIL；第 6 届跨届 DM 身份 unqualified。第 1 届 jw_tsgait_11 局部严重误差仍保留；配对未获同步/动力学资格。'
            actors = []
            if len(rows) != total or len({r['actor_id'] for r in rows}) != total:
                raise ValueError('Scoped A roster missing or duplicated')
            for row in rows:
                aid = row['actor_id']; refs = row['result']
                evaluation, ev_link = read_link(refs['evaluation'])
                gate, gate_link = read_link(refs['gate'])
                passed = refs['passed']
                if (type(passed) is not bool or gate['actor_id'] != aid or evaluation['actor_id'] != aid
                        or gate['object'] != evaluation['binding'] or gate['evaluation'] != refs['evaluation']
                        or gate['certificate'] != refs['certificate'] or gate['passed'] is not passed
                        or evaluation['status'] != ('PASS' if passed else 'FAIL')
                        or any(doc.get(flag) is not False for doc in (gate, evaluation) for flag in false_flags)):
                    raise ValueError('Scoped A actor, gate, evaluation or grant mismatch: ' + aid)
                links = [gate_link, ev_link]
                if passed:
                    certificate = validate_a_certificate(refs['certificate'])
                    _, certificate_link = read_link(refs['certificate']); links.insert(0, certificate_link)
                    if (certificate['binding'] != gate['object'] or certificate['evaluation'] != refs['evaluation']
                            or not all(evaluation['check_statuses'].values()) or evaluation['failures'] or gate['issues']):
                        raise ValueError('Scoped A certificate identity/check mismatch: ' + aid)
                elif refs['certificate'] is not None or not evaluation['failures']:
                    raise ValueError('Honest FAIL ledger missing: ' + aid)
                actors.append({'actor_id': aid, 'admission': 'admit' if passed else 'retained',
                    'admission_label': 'scoped A PASS' if passed else 'scoped A FAIL',
                    'mapping': 'osim', 'A_status': 'not_certified', 'numeric_passed': passed,
                    'current_stage': {'label': '限定范围证书 PASS' if passed else '限定范围 FAIL',
                        'state': 'passed_scoped' if passed else 'not_passed', 'version': entry['version'],
                        'updated_at': links[0]['modified_at'], 'evidence_sha256': links[0]['sha256']},
                    'phase_a': {'status': 'PASS' if passed else 'FAIL', 'scopes': evaluation['scopes'],
                        'partition': partitions.get(aid), 'evidence': links,
                        'quarantined_motions': evaluation.get('quarantined_motions', [])},
                    'k2_0_scoped_allowed': False, 'target_model_ready': False,
                    'handoff_reason': 'no_K_target_or_projection_adapter_registered',
                    'issues': list(evaluation['failures']) + [disclosure], 'evidence': links[0]})
            if sum(r['numeric_passed'] for r in actors) != passed_count:
                raise ValueError('Scoped A pass count differs from reviewed result')
            for row in exclusions:
                actors.append({'actor_id': row['actor_id'], 'admission': 'exclude', 'admission_label': '来源除名',
                    'mapping': 'excluded', 'A_status': 'not_certified', 'numeric_passed': None,
                    'target_model_ready': False, 'k2_0_scoped_allowed': False, 'handoff_reason': 'source_excluded',
                    'issues': [row['exclusion_reason']], 'evidence': disposition_link})
            result[source_id] = {'state': 'available', 'actors': actors, 'evidence': source_links,
                'counts': {'registered': total+len(exclusions), 'admitted': passed_count, 'excluded': len(exclusions),
                    'retained': total-passed_count, 'mapped': total, 'numeric_passed': passed_count, 'numeric_evaluated': total},
                'eligibility_summary': f'scoped A {passed_count}/{total} PASS · {total-passed_count} FAIL · {len(exclusions)} 除名',
                'detail': detail, 'remaining': disclosure + ' 全局 A/K/惯性/力学资格均为 false；不授予 K 目标就绪。'}
        return result

    def _pilot_snapshot(self,cfg):
        """Metadata-only 25-actor roster; never call the historical roster reader."""
        spec=cfg['handoff'];contract=load_contract(spec['contract'])
        version=spec.get('actor_version','v1')
        # Verify scoped A first: missing/tampered evidence must revoke the whole
        # current snapshot, never quietly fall back to the pre-merge TODO cards.
        phase_a=self._phase_a_snapshot(cfg) if version=='v3.3' else {}
        if version in ('v2','v3','v3.1','v3.2','v3.3') and spec.get('external_run_root')!=contract.get(version.replace('.','_')+'_run_root'):
            raise ValueError('Evidence root differs from the pinned contract')
        if version in ('v3.2','v3.3') and spec.get('frozen_run_roots')!=contract.get('reused_projection_run_roots'):raise ValueError('Unregistered reused evidence roots')
        _,contract_link=self.reader.read(spec['contract'])
        pilot,pl=self.reader.read(cfg['development_pilot']['index'])
        expected=contract['development_projection_actors'] if version in ('v3','v3.1','v3.2','v3.3') else contract['partition_policy']['pilot_actors']
        if set(pilot['actors'])!=set(expected):
            raise ValueError('Evidence must cover exactly the registered development actors')
        actors=[];summaries=[]
        for row in contract['allowlist']:
            ready=False;reason='target_not_ready';link=None
            try:
                if version=='v3.3':
                    target=request_v3_3_actor(spec['contract'],row['source_id'],row['actor_id'],row['motions'][0],spec['solver_identity'])
                    verify_v3_3_receipt(target,pilot['actors'][row['actor_id']]['final_receipt'])
                elif version=='v3.2':
                    target=request_v3_2_actor(spec['contract'],row['source_id'],row['actor_id'],row['motions'][0],spec['solver_identity'])
                    verify_v3_2_receipt(target,pilot['actors'][row['actor_id']]['final_receipt'])
                elif version=='v3.1':
                    target=request_v3_1_actor(spec['contract'],row['source_id'],row['actor_id'],row['motions'][0],spec['solver_identity'])
                    verify_v3_1_receipt(target,pilot['actors'][row['actor_id']]['final_receipt'])
                elif version=='v3':
                    target=request_v3_actor(spec['contract'],row['source_id'],row['actor_id'],row['motions'][0],spec['solver_identity'])
                    verify_final_receipt(target,pilot['actors'][row['actor_id']]['final_receipt'])
                else:
                    target=request_actor(spec['contract'],row['source_id'],row['actor_id'],row['motions'][0],
                                         actor_version=version,solver_config=spec['solver_identity'])
                ready=True;reason=None
                if pilot['actors'][row['actor_id']]['receipt']!=target.receipt.as_dict():
                    raise ValueError('Dashboard and gate target identities differ')
                evaluation,link=self.reader.read(pilot['actors'][row['actor_id']]['evaluation'])
                validated=read(target.receipt.as_dict())['independent_validation']
                if pilot['actors'][row['actor_id']]['evaluation'] not in validated:
                    raise ValueError('Displayed evaluation is outside the frozen target receipt')
                if evaluation['actor_id']!=row['actor_id'] or not evaluation['model_hashes_unchanged']:
                    raise ValueError('Pilot evaluation identity changed')
                for record in evaluation['records']:
                    rec,_=self.reader.read(record)
                    if version in ('v3','v3.1','v3.2','v3.3'):
                        # load_actor already rehashed every direct validation
                        # asset in this request. Require exact membership;
                        # avoid hashing the same trajectory twice per refresh.
                        if record not in validated or any(ref not in validated for ref in (rec['states'],rec['errors'],rec['dynamics']['arrays'])):
                            raise ValueError('Trajectory evidence outside verified receipt')
                        if version in ('v3.1','v3.2','v3.3') and rec['dynamics']['derivatives'] not in validated:
                            raise ValueError('Segment derivatives outside verified receipt')
                    else:verify_asset(rec['states'])
                summaries.append({'actor_id':row['actor_id'],'scopes':evaluation['scopes'],'evidence':link,
                                  'version':version,'domain_rows':evaluation.get('domain_rows'),
                                  'ablation_summary':evaluation.get('ablation_summary'),
                                  'jumps':evaluation.get('jumps'),'dynamics':evaluation.get('dynamics'),
                                  'comparison_v3':evaluation.get('comparison_v3'),'comparison_v3_1':evaluation.get('comparison_v3_1'),'comparison_v3_2':evaluation.get('comparison_v3_2'),'projection_mode':evaluation.get('projection_mode'),'source_events':evaluation.get('source_events'),'fixed_v3_standing':evaluation.get('fixed_v3_standing'),
                                  'standing':evaluation.get('standing'),'native_max_m':evaluation.get('native_max_m')})
            except HandoffRejected as exc:
                if exc.reason not in ('target_not_ready','heldout_test_sealed'):raise
                reason=exc.reason
            actors.append({'source_id':row['source_id'],'actor_id':row['actor_id'],'partition':row['partition'],
                'target_model_ready':ready,'handoff_reason':reason,'target_reason':reason,
                'k2_0_scoped_allowed':ready,'historically_source_admitted':True,
                'admission':'retained','mapping':'osim' if ready else 'pending','A_status':'not_certified',
                'numeric_passed':None,'evidence':link,'issues':[('开发期封存：不读取动作或演员证据' if row['partition']=='heldout_test'
                    else '目标结构就绪；逐帧误差与收敛结果单独披露' if ready else '未扩跑；目标未就绪')],
                'admission_label':row['partition']+' · '+('target_ready' if ready else reason)})
        sources=[]
        for s in cfg['sources']:
            rows=[a for a in actors if a['source_id']==s['id']]
            for denied in contract['denied_actors']:
                if denied['source_id']==s['id']:
                    rows.append({'actor_id':denied['actor_id'],'admission':'exclude' if denied['reason']=='source_excluded' else 'retained',
                        'mapping':'excluded','A_status':'not_certified','numeric_passed':None,
                        'admission_label':denied['reason'],'k2_0_scoped_allowed':False,'target_model_ready':False,
                        'handoff_reason':denied['reason'],'issues':['冻结处置登记；本轮未读取该演员动作或重新评估。']})
            sources.append({'id':s['id'],'title':s['title'],'kind':s['kind'],
                'state':'available' if rows else 'deferred','actors':rows,'evidence':[],
                'counts':{'registered':len(rows),'admitted':sum(a.get('partition')=='development' for a in rows),
                    'excluded':sum(a['admission']=='exclude' for a in rows),'retained':sum(a.get('partition')=='heldout_test' for a in rows),
                    'mapped':sum(a['target_model_ready'] for a in rows),'numeric_evaluated':0},
                'eligibility_summary':('历史冻结 BVH 16/16；开发期 11 Dev / 5 Held-Out Sealed' if s['id']=='collaborate_bvh'
                    else '历史冻结 Andy 9/10，1 FAIL / 3 除名；开发期 5 Dev / 4 Held-Out Sealed' if s['id']=='andy_optical' else '本轮未运行'),
                'detail':s['detail'],'remaining':('本轮16位Dev G1因果投影；原披露：' if version in ('v3','v3.1','v3.2','v3.3') else '本轮仅两位开发演员构型投影；原披露：')+s['remaining']})
        baseline_index,bl=self.reader.read(spec['baseline_index']);baselines=[]
        for source in sources:
            if source['id'] in phase_a:
                prior_disclosure=source['remaining']
                source.update(phase_a[source['id']])
                source['remaining'] += ' 历史披露：'+prior_disclosure
        for b in baseline_index['methods']:
            if version in ('v2','v3','v3.1','v3.2','v3.3'):
                # Historical certificates may reference task fixtures whose
                # development partition is not registered. Display the frozen
                # index only; never re-open those tasks from a refresh.
                previous=next(r for r in cfg['baselines'] if r['method']==b['method'])
                disclosure=('DART 独立点与参数 FK 双通道历史差异约39.53 mm。' if b['method']=='dart' else
                    'HumanML RIC 与可用 rotation-6D 分列；颈、腕、轴向缺口保留，不授予 full-SE3。' if b['method'] in ('motionlcm','omnicontrol') else
                    'SMPL-X/SOMA 模板附加节点不是独立观测或解剖真值。' if b['method'] in ('kimodo','chois','primal') else '')
                baselines.append({'method':b['method'],'title':previous['title'],'actor':previous['actor'],
                    'state':'available','numeric_passed':None,'scoped_binding_passed':None,
                    'historical_scoped_binding_passed':b['passed'],
                    'scoped_binding_scope':'历史登记；本轮不重新读取任务证据','scoped_ROM_scope':'历史公式绑定范围',
                    'audit_error':'历史披露：'+disclosure+'本轮未读取任务资产。',
                    'remaining':'历史登记 scoped 绑定 PASS；本轮只验索引，不进行基线K拟合。'+previous['remaining'],'evidence':[bl]})
                continue
            c=validate_representation_certificate(b['certificate']);_,cl=self.reader.read(b['certificate'])
            baselines.append({'method':b['method'],'title':b['method'],'actor':'冻结表示绑定；本轮未拟合',
                'state':'available','numeric_passed':b['passed'],'scoped_binding_passed':b['passed'],
                'scoped_binding_scope':c['scope'],'scoped_ROM_scope':c['ROM_binding_scope'],
                'remaining':json.dumps(c['disclosures'],ensure_ascii=False)+'；本轮未进行8基线降级拟合。',
                'evidence':[cl]})
        now=datetime.now(timezone.utc).isoformat()
        return {'schema':'development-pilot-dashboard-v1','generated_at':now,'latest_evidence_at':pl['modified_at'],
            'A_qualified':False,'k2_0_allowed':False,'inertia_verified':False,'force_eligible':False,
            'unified_phase_a':{'sources':list(phase_a),'status':'verified_scoped_only'},
            'gate':{'status':'not_passed','k2_0_allowed':False,
                    'error':'全局 A 未授予；本页核验'+str(len(expected))+'位 Dev 投影与留出封存状态。'},
            'sources':sources,'baselines':baselines,'jobs':[{'title':str(len(expected))+'位 Dev 构型投影 '+version,'state':'completed',
                'message':('9位留出演员封存；16位Dev目标冻结；' if version in ('v3','v3.1','v3.2','v3.3') else '9位留出演员封存；其余14位Dev未扩跑；')+'误差是有限求解的实测本底，未证明数学下界。',
                'completed':sum(a['target_model_ready'] for a in actors),'total':len(expected),'unit':'位开发演员','evidence':pl}],
            'handoff':{'status':'development_pilot','contract':contract_link,'source_admitted_count':25,
                'actor_version':version,
                'baseline_evidence_mode':'historical_index_only' if version in ('v2','v3','v3.1','v3.2','v3.3') else 'full_frozen_evidence',
                'development_count':16,'heldout_sealed_count':9,'target_ready_count':sum(a['target_model_ready'] for a in actors),
                'baseline_scoped_passed':sum(b['passed'] for b in baseline_index['methods']),
                'actors':actors,'denied_actors':contract['denied_actors'],'pilot_summaries':summaries,
                'historical_admission_is_current_read_permission':False,'A_qualified':False,'k2_0_allowed':False}}
