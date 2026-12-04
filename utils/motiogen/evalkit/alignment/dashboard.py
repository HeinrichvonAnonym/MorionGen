"""Read-only live A progress. Diagnostic success never becomes an A certificate."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from .optical_metrics import summarize_actor


class EvidenceReader:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.cache = {}
        self.links = {}

    def read(self, value):
        ref = value if isinstance(value, dict) else None
        path = Path(ref['path'] if ref else value)
        path = (self.root / path).resolve() if not path.is_absolute() else path.resolve()
        # The monitor exposes only project evidence, not arbitrary host files.
        if not path.is_relative_to(self.root):
            raise ValueError('Evidence is outside this worktree')
        st = path.stat()
        version = (st.st_mtime_ns, st.st_size)
        old = self.cache.get(path)
        if old is None or old[0] != version:
            raw = path.read_bytes()
            old = (version, hashlib.sha256(raw).hexdigest(), json.loads(raw))
            self.cache[path] = old
        if ref and old[1] != ref['sha256']:
            raise ValueError('Frozen evidence identity changed: ' + str(path.relative_to(self.root)))
        key = hashlib.sha256(str(path).encode()).hexdigest()[:24]
        self.links[key] = path
        return old[2], {'label': str(path.relative_to(self.root)), 'url': '/evidence/' + key,
                        'sha256': old[1], 'modified_at': datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat()}


def actor_row(actor_id, admission='retained', mapping='pending', numeric=None, issues=None):
    return {'actor_id': actor_id, 'admission': admission, 'mapping': mapping,
            'numeric_passed': numeric, 'issues': issues or [], 'A_status': 'not_certified'}


def motion_counts(actor):
    if actor.get('decision')=='retained_pending_admission' and 'original_records' in actor:
        return {'original':actor['original_records'],'kept':0,'excluded':0,'pending':actor['original_records']}
    if 'original_records' in actor and 'accepted_records' in actor:
        total,kept=actor['original_records'],actor['accepted_records']
    elif 'original_files' in actor and 'accepted_files' in actor:
        total,kept=actor['original_files'],actor['accepted_files']
    elif 'known_original_motion_families' in actor and actor['decision']=='exclude':
        total,kept=actor['known_original_motion_families'],0
    elif 'known_original_motion_families' in actor and 'compatible_source_core' in actor:
        total,kept=actor['known_original_motion_families'],actor['largest_compatible_motion_core']
    else:return None
    if not 0<=kept<=total:raise ValueError('Invalid original/retained source counts')
    return {'original':total,'kept':kept,'excluded':total-kept}


def source_rows(kind, documents):
    """Project only explicit receipt fields; missing evidence remains unknown."""
    rows = []
    if kind in ('bvh', 'han_b3d', 'xsens', 'andy_optical'):
        admission = documents['admission']
        mappings = {r['actor_id']: r for r in documents.get('mapping', {}).get('actors', [])}
        for a in admission['actors']:
            aid = a['actor_id']
            lookup = 'bvh/' + aid if kind == 'bvh' else aid
            m = mappings.get(lookup)
            decision = a['decision']
            if decision not in ('admit', 'exclude','retained_pending_admission'):
                raise ValueError('Unknown admission decision')
            row = actor_row(aid, decision)
            row['motions'] = motion_counts(a)
            if decision=='retained_pending_admission':
                row['issues']=['原始光学记录按模态分离及短缺口规则重新复核；未自动准入。']
            elif decision == 'exclude':
                row.update(mapping='excluded', issues=[a.get('reason', '按来源缺陷筛查除名')])
            elif kind == 'bvh' and m:
                row.update(mapping='osim', numeric_passed=m.get('status') == 'passed')
                audited = next((v for v in documents.get('conclusion_audit', {}).get('rows', []) if v['actor_id'] == lookup), None)
                if audited:
                    row['numerical_error'] = {k: audited[k] for k in ('position_max_m', 'rotation_max_rad', 'records', 'frames', 'FK_frames')}
            elif kind == 'xsens':
                # An admission receipt alone does not prove a full-body OSIM map.
                row.update(mapping='clusters', issues=['仅头、胸、骨盆虚拟点簇；全身 OSIM 映射未验收'])
            elif kind == 'andy_optical' and m:
                row.update(mapping='surface', calibration=m['calibration'], metrics=summarize_actor(m))
            rows.append(row)
    elif kind == 'optical':
        diagnostic = {a['actor_id']: a for a in documents.get('chirality', {}).get('actors', [])}
        admission = {a['actor_id']: a for a in documents.get('admission', {}).get('actors', [])}
        if admission and set(admission)!={a['actor_id'] for a in documents['mapping']['actors']}:
            raise ValueError('Optical admission and mapping actor roster differs')
        for a in documents['mapping']['actors']:
            row = dict(actor_row(a['actor_id'], mapping='surface'), calibration=a['calibration'], metrics=summarize_actor(a))
            if a['actor_id'] in admission:
                ad=admission[a['actor_id']]
                row.update(admission=ad['decision'],motions=motion_counts(ad))
                if ad['decision']=='exclude':row['mapping']='excluded'
            if a['actor_id'] in diagnostic:
                d = diagnostic[a['actor_id']]
                row['issues'].append(f"原始头簇方向反转：{d['any_opposite_sign_recordings']}/{d['original_recordings']} 条；独立原始点位证据，不等于完整 A 通过")
            rows.append(row)
    elif kind == 'provided':
        for a in documents['mapping']['actors']:
            rows.append(actor_row(a['actor_id'], mapping='osim', numeric=a.get('status') == 'passed'))
    elif kind in ('grouvel', 'laas'):
        for a in documents['mapping'][kind]['actors']:
            rows.append(actor_row(a['actor_id'], mapping='surface', issues=list(a['calibration_failures'].values())))
    elif kind == 'grand':
        for a in documents['mapping']['collections']:
            rows.append(actor_row(a['actor'] + ' / collection ' + a['competition'], mapping='surface',
                                  issues=list(a['calibration_failures'].values())))
    elif kind == 'planar':
        from .transforms import numerical_precision
        bound = numerical_precision(**documents['definition']['config']['numerical_budget']).translation_m
        for a in documents['mapping']['actors']:
            issues = ['二维测量误差依据未完成']
            if a['actor_id'].endswith('/P4'):
                issues.append('P4 标定通道异常，留出最大误差约 249 mm')
            rows.append(actor_row(a['actor_id'], mapping='planar', numeric=a['sdk_max_m'] <= bound, issues=issues))
    elif kind == 'neck':
        by_actor = {}
        for a in documents['mapping']['rows']:
            row = by_actor.setdefault(a['actor_id'], actor_row(a['actor_id'], mapping='decoded'))
            if a['entire_head_constant'] or a['entire_sacrum_constant']:
                row['issues'].append(a['id'] + '：头或骶部三列整段恒定')
        rows = list(by_actor.values())
    elif kind != 'deferred':
        raise ValueError('Unknown source view')
    return rows


def progress_job(reader, spec):
    """Add source/stage labels without changing frozen experimental evidence."""
    path = spec['path'] if isinstance(spec, dict) else spec
    job, link = reader.read(path)
    result = dict(job, evidence=link)
    if isinstance(spec, dict):
        for key in ('title', 'source_label', 'phase_label', 'population_label', 'admission_effect'):
            if key in spec:
                result[key] = spec[key]
    return result


class Dashboard:
    def __init__(self, root, config):
        self.root = Path(root).resolve()
        self.config = Path(config).resolve()
        self.reader = EvidenceReader(root)
        self.lock = RLock()

    def snapshot(self):
        with self.lock:
            cfg, config_link = self.reader.read(self.config)
            protocol, _ = self.reader.read(cfg['protocol'])
            if ({x['id'] for x in cfg['sources']} != {x['id'] for x in protocol['gold_sources']}
                    or len(cfg['sources']) != len(protocol['gold_sources'])
                    or {x['method'] for x in cfg['baselines']} != set(protocol['baseline_representations'])
                    or len(cfg['baselines']) != len(protocol['baseline_representations'])):
                raise ValueError('Dashboard must retain every gold source and all eight baselines')
            sources = []
            for spec in cfg['sources']:
                row = {k: spec[k] for k in ('id', 'title', 'kind', 'detail', 'remaining')}
                row.update(actors=[], evidence=[], state='available', error=None)
                try:
                    docs = {}
                    for key, path in spec.get('inputs', {}).items():
                        docs[key], link = self.reader.read(path)
                        row['evidence'].append(link)
                    row['actors'] = source_rows(spec['kind'], docs)
                    if spec['kind']=='andy_optical' and (docs.get('independent_optical_summary') or docs.get('historical_optical_summary')):
                        from .requirements import checked_requirements
                        registry,_=self.reader.read(cfg['required'])
                        bindings=checked_requirements(registry)
                        historical=not bool(docs.get('independent_optical_summary'))
                        summary=docs['historical_optical_summary'] if historical else docs['independent_optical_summary']
                        current={a['actor_id']:a for a in summary['actors']}
                        if set(current)!={a['actor_id'] for a in row['actors']}:
                            raise ValueError('Independent optical summary changed the original actor roster')
                        for actor in row['actors']:
                            result=current[actor['actor_id']]
                            if result.get('modality')!='optical':raise ValueError('Wrong modality in optical progress')
                            binding=bindings['actor:'+actor['actor_id']+':optical']
                            if not historical and any(binding.get(k)!=result.get(k) for k in ('model','mapping')):
                                raise ValueError('Optical card differs from the current object index')
                            _,link=self.reader.read(result['evidence'])
                            actor['independent_optical']={**result,'evidence':link,'historical_stopped_method':historical}
                            if result.get('fixed_geometry_necessity'):
                                necessity=result['fixed_geometry_necessity']
                                _,proof_link=self.reader.read(necessity['evidence'])
                                actor['independent_optical']['fixed_geometry_necessity']={**necessity,'evidence':proof_link}
                            if result['model'] and not historical:
                                actor['mapping']='osim'
                                actor['numeric_passed']=result['implementation_probe']['passed']
                            actor['issues']=['旧逐段点簇方法已停止；其误差和失败只作历史诊断，不是全身 IK 结果。新路线保留13人/195条清洗，工程阈值等待实际全身 IK 分布后确认。' if historical else '候选模型与验收资格分开：原始13人重新核查，没有因候选建立而自动恢复准入。']
                    if spec['kind']=='andy_optical' and spec.get('articulated_run'):
                        from .optical_articulated_view import current_cards,published_card
                        cards=current_cards(self.reader,spec['articulated_run'])
                        if docs.get('articulated_publication'):
                            from .requirements import checked_requirements
                            registry,_=self.reader.read(cfg['required']);bindings=checked_requirements(registry)
                            for ref in docs['articulated_publication']['reports']:
                                report,_=self.reader.read(ref);aid=report['natural_actor_id']
                                if aid not in cards or cards[aid].get('model')!=report['model']:
                                    raise ValueError('Published optical metrics refer to another run')
                                cards[aid].update(published_card(self.reader,ref,bindings['actor:'+aid+':optical']))
                        for actor in row['actors']:
                            if actor['actor_id'] in cards:
                                actor['articulated_optical']=cards[actor['actor_id']]
                                if cards[actor['actor_id']].get('publication_verified'):actor['mapping']='osim'
                    if spec['kind']=='andy_optical' and docs.get('qtm_session_bindings'):
                        groups=docs['qtm_session_bindings']['groups']
                        _,session_link=self.reader.read(spec['inputs']['qtm_session_bindings'])
                        for actor in row['actors']:
                            selected=[g for g in groups if g['actor_id']==actor['actor_id']]
                            if len(selected)>1:
                                actor['acquisition_sessions']={
                                    'groups':[{'records':len(g['records']),
                                               'calibration_references':g['declared_calibration_references']}
                                              for g in selected],
                                    'evidence':session_link,'source_disposition_changed':False}
                    if spec['kind']=='andy_optical' and docs.get('cross_source_summary'):
                        current={a['actor_id']:a for a in docs['cross_source_summary']['actors']}
                        for actor in row['actors']:
                            if actor['admission'] != 'admit': continue
                            result=current.get(actor['actor_id'])
                            if result is None:continue
                            _,link=self.reader.read(result['evidence'])
                            actor['cross_source_fixed_mapping']={
                                'status':result['status'],'frames':result.get('frames',0),
                                'records':result.get('records_evaluated',0),'groups':result.get('validation_groups',{}),
                                'error':result.get('error'),'evidence':link,'A_qualified':False}
                    if spec['kind']=='andy_optical' and docs.get('optical_observation_summary'):
                        current={a['actor_id']:a for a in docs['optical_observation_summary']['actors']}
                        for actor in row['actors']:
                            if actor['admission'] != 'admit': continue
                            result=current.get(actor['actor_id'])
                            if result is None:continue
                            _,link=self.reader.read(result['evidence'])
                            actor['optical_observation_mapping']={
                                'status':result['status'],'records':result.get('records_evaluated',0),
                                'frames':result.get('frames',0),'groups':result.get('validation_groups',{}),
                                'unobserved_bodies':result.get('unobserved_bodies',[]),
                                'reason':result.get('reason'),'evidence':link,'A_qualified':False}
                    if spec['kind']=='andy_optical' and docs.get('optical_mapping_comparison'):
                        current={a['actor_id']:a for a in docs['optical_mapping_comparison']['actors']}
                        _,link=self.reader.read(spec['inputs']['optical_mapping_comparison'])
                        for actor in row['actors']:
                            if actor['admission'] != 'admit': continue
                            result=current.get(actor['actor_id'],{})
                            if result.get('auxiliary_frame_drift'):
                                actor['optical_frame_drift']={'groups':result['auxiliary_frame_drift'],
                                    'shape_from_optical_only':True,'evidence':link,'A_qualified':False}
                    if spec['kind']=='andy_optical' and docs.get('rotation_invariant_summary'):
                        current={a['actor_id']:a for a in docs['rotation_invariant_summary']['actors']}
                        for actor in row['actors']:
                            if actor['admission'] != 'admit': continue
                            result=current.get(actor['actor_id'])
                            if not result or result['status']!='rotation_invariant_diagnostic_complete':continue
                            _,link=self.reader.read(result['evidence'])
                            actor['fixed_rotation_necessity']={'groups':result['groups'],
                                'records':result['records'],'frames':result['frames'],
                                'evidence':link,'A_qualified':False}
                    if spec['kind']=='xsens' and docs.get('native_observation_index'):
                        observed={a['actor_id']:a for a in docs['native_observation_index']['actors']}
                        for actor in row['actors']:
                            if actor['actor_id'] not in observed:continue
                            result,link=self.reader.read(observed[actor['actor_id']]['result'])
                            if result.get('status')=='frozen_observation_transport_evaluated':
                                actor['native_observation_conversion']={
                                    'point_max_m':max(result['per_site_maximum_m'].values()),
                                    'sites':len(result['per_site_maximum_m']),'frames':result['frames'],
                                    'records':len(result['records']),
                                    'passed':result['stored_value_conversion_passed'],'evidence':link,
                                    'A_qualified':False}
                    if spec['kind']=='xsens' and docs.get('point_mapping_summary'):
                        observed={a['actor_id']:a for a in docs['point_mapping_summary']['actors']}
                        for actor in row['actors']:
                            result=observed.get(actor['actor_id'])
                            if not result or not result.get('mapping'):continue
                            _,link=self.reader.read(result['evidence'])
                            actor['point_mapping_conversion']={
                                'records':result['records'],'frames':result['frames'],'parts':result['parts'],
                                'fields':result['source_point_fields'],'unique_fields':result['uniquely_owned_point_fields'],
                                'ambiguous_fields':result['ambiguous_point_fields'],
                                'conditional_fields':result.get('conditionally_assigned_point_fields',0),
                                'evidence':link,'A_qualified':False}
                    if spec['kind']=='xsens' and docs.get('native_angle_summary'):
                        observed={a['actor_id']:a for a in docs['native_angle_summary']['actors']}
                        for actor in row['actors']:
                            result=observed.get(actor['actor_id'])
                            if not result or not result.get('mapping'):continue
                            _,link=self.reader.read(result['evidence'])
                            actor['native_angle_conversion']={k:result[k] for k in
                                ('records','frames','maximum_error_deg','maximum_input_bound_deg','failed_joint_frames','groups')}
                            actor['native_angle_conversion'].update(evidence=link,A_qualified=False)
                    if spec['kind']=='xsens' and docs.get('actor_feature_summary'):
                        observed={a['actor_id']:a for a in docs['actor_feature_summary']['actors']}
                        for actor in row['actors']:
                            result=observed.get(actor['actor_id'])
                            if not result or result['source_admission']!='admit':continue
                            _,link=self.reader.read(result['result'])
                            actor['actor_feature_binding']={k:result[k] for k in
                                ('records','frames','binding_checks_passed','rotation_chains','features')}
                            actor['actor_feature_binding'].update(evidence=link,A_qualified=False)
                    if spec['kind']=='xsens' and docs.get('component_reuse'):
                        proof=docs['component_reuse']
                        _,link=self.reader.read(spec['inputs']['component_reuse'])
                        for actor in row['actors']:
                            components=[t['task'] for t in proof['tasks']
                                        if (t['task']!='c3d_points' or docs.get('point_mapping_summary',{}).get('index')==t['old_index'])
                                        if any(a['actor_id']==actor['actor_id'] and a['model_equivalence']
                                               for a in t['actors'])]
                            if components:
                                actor['component_reuse']={'components':components,'evidence':link,
                                    'new_motion_evaluation':False,'A_qualified':False}
                    if spec['kind'] == 'bvh' and 'conclusion_audit' in docs:
                        from .dashboard_comparisons import bvh_summary
                        row['numerical_summary'] = bvh_summary(docs['conclusion_audit'])
                    for actor in row['actors']:
                        if 'calibration' in actor:
                            cal, link = self.reader.read(actor.pop('calibration'))
                            actor['issues'].extend(cal.get('failures', {}).values())
                            actor['evidence'] = link
                    row['counts'] = {
                        'registered': len(row['actors']),
                        'admitted': sum(a['admission'] == 'admit' for a in row['actors']),
                        'excluded': sum(a['admission'] == 'exclude' for a in row['actors']),
                        'retained': sum(a['admission'] in ('retained','retained_pending_admission') for a in row['actors']),
                        'mapped': sum(a['mapping'] not in ('pending', 'decoded', 'excluded') for a in row['actors']),
                        'numeric_passed': sum(a['numeric_passed'] is True for a in row['actors']),
                        'numeric_evaluated': sum(a['numeric_passed'] is not None for a in row['actors']),
                    }
                    motion_rows=[a['motions'] for a in row['actors'] if a.get('motions') is not None]
                    row['motions'] = ({key:sum(a[key] for a in motion_rows) for key in ('original','kept','excluded')}
                                      if motion_rows and len(motion_rows)==len(row['actors']) else None)
                    if row['motions'] is not None and any(a.get('pending') for a in motion_rows):
                        row['motions']['pending']=sum(a.get('pending',0) for a in motion_rows)
                    if spec['kind'] == 'deferred':
                        row['state'] = 'deferred'
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    row.update(state='unavailable', error=str(exc), counts=None)
                sources.append(row)
            baselines = []
            for spec in cfg['baselines']:
                row = dict(spec, state='available', numeric_passed=None, A_status='not_certified', evidence=[])
                try:
                    doc, link = self.reader.read(spec['result'])
                    row['evidence'].append(link)
                    if spec['method'] in ('motionlcm', 'omnicontrol'):
                        match = next(x for x in doc['methods'] if x['method'] == spec['method'])
                        row['numeric_passed'] = match['operator_mapping_passed'] is True
                    else:
                        row['numeric_passed'] = doc.get('status') == 'passed'
                except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
                    row.update(state='unavailable', error=str(exc))
                if spec.get('audit'):
                    try:
                        review, link = self.reader.read(spec['audit'])
                        row['evidence'].append(link)
                        if spec['method'] in ('motionlcm', 'omnicontrol'):
                            gaps = [x['RIC_position_channel_discrepancy_m'] for x in review['rows']
                                    if x['role'] == 'actual_generated']
                        else:
                            gaps = [x['original_output_points_vs_pose_FK_max_m'] for x in review['checks']
                                    if x['role'] == 'actual']
                        row['audit_summary'] = {
                            'original_points_vs_pose_FK_max_m': max(gaps),
                            'common_target_actor_transform_qualified': review['common_target_actor_transform_qualified'],
                            'scope': review['scope'],
                        }
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        row['audit_error'] = str(exc)
                baselines.append(row)
            gate = {'status': 'unknown', 'k2_0_allowed': False}
            try:
                from .requirements import checked_requirements
                from .round_gate import round_qualification_gate
                from .artifacts import asset
                required, link = self.reader.read(cfg['required'])
                scope_path = self.root / cfg['scope']
                receipts = {}
                if cfg.get('certificates'):
                    refs, _ = self.reader.read(cfg['certificates'])
                    for key, ref in refs.items():
                        receipts[key], _ = self.reader.read(ref)
                g = round_qualification_gate(checked_requirements(required), receipts, asset(scope_path))
                gate = {'status': g['status'], 'k2_0_allowed': g['k2_0_allowed'],
                        'required': g['current_round_required_count'], 'deferred': len(g['deferred_objects']),
                        'passed': sum(v == 'passed' for v in g['current_round_gate']['rows'].values()),
                        'evidence': link}
                # Only the certificate gate can upgrade an actor's A status.
                for source in sources:
                    for actor in source['actors']:
                        aid = actor['actor_id']
                        if source['id'] == 'collaborate_bvh':
                            aid = 'bvh/' + aid
                        suffix=':optical' if source['id']=='andy_optical' and cfg.get('modality_split') else ''
                        if g['current_round_gate']['rows'].get('actor:' + aid+suffix) == 'passed':
                            actor['A_status'] = 'passed_actor_certificate'
            except (OSError, ValueError, KeyError, TypeError) as exc:
                gate['error'] = str(exc)
            jobs = []
            from .live_jobs import pipeline_job
            for spec in cfg.get('live_pipelines', []):
                try:
                    jobs.append(pipeline_job(self.reader, spec))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    jobs.append({'title': spec['title'], 'state': 'unknown', 'message': str(exc)})
            for spec in cfg.get('live_progress', []):
                path = spec['path'] if isinstance(spec, dict) else spec
                try:
                    jobs.append(progress_job(self.reader, spec))
                except FileNotFoundError:
                    jobs.append({'title': '等待登记实验', 'state': 'not_started', 'path': path})
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    jobs.append({'title': '实验进度暂不可读', 'state': 'unknown', 'error': str(exc)})
            links = [e for s in sources + baselines for e in s['evidence']]
            comparisons = None
            if cfg.get('andy_comparison'):
                from .dashboard_comparisons import andy_comparisons
                try:
                    comparisons = andy_comparisons(self.reader, self.root, cfg['andy_comparison'])
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    comparisons = {'error': str(exc), 'actors': [], 'A_qualified': False}
            return {'generated_at': datetime.now(timezone.utc).isoformat(), 'refresh_seconds': 30,
                    'latest_evidence_at': max((x['modified_at'] for x in links), default=None),
                    'sources': sources, 'baselines': baselines, 'gate': gate, 'jobs': jobs,
                    'config': config_link, 'diagnostic_pass_is_not_A': True, 'andy_comparison': comparisons}

    def evidence(self, key):
        with self.lock:
            path = self.reader.links.get(key)
            if path is None or path.suffix not in ('.json', '.md', '.log'):
                raise FileNotFoundError(key)
            return path.read_bytes()
