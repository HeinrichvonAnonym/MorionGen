"""Read-only, same-cohort comparisons; never select a runtime fitting method."""
from pathlib import Path


UPPER = ('Head', 'Neck', 'T8', 'RightShoulder', 'LeftShoulder')


def bvh_summary(document):
    rows = document['rows']
    return {'actors': len(rows), 'passed_actors': sum(r['passed'] is True for r in rows),
            'records': sum(r['records'] for r in rows), 'geometry_frames': sum(r['frames'] for r in rows),
            'FK_frames': sum(r['FK_frames'] for r in rows),
            'position_max_m': max(r['position_max_m'] for r in rows),
            'rotation_max_rad': max(r['rotation_max_rad'] for r in rows),
            'scope': 'BVH 源运动学 → 当前源骨架 OSIM；全帧局部几何，独立抽样 FK；不等于人体测量准确度或完整 A',
            'A_qualified': False}


def summarize_candidate(label, records, expected, bodies, kind):
    """Only complete, identical validation source identities can be ranked."""
    metric = ('fixed_local_mapping_vs_original_body_origin' if kind == 'functional'
              else 'OSIM_vs_original_positions')
    numeric = ('native_implementation_diagnostic_passed' if kind == 'functional'
               else 'numeric_realization_diagnostic_passed')
    rows = [r for r in records if r['role'] == 'validation']
    actual = sorted((r['source']['sha256'], r['frames']) for r in rows)
    required = sorted((r['result']['sha256'], r['frames']) for r in expected if r['role'] == 'validation')
    full = (actual == required and bool(required) and len(set(actual)) == len(actual)
            and all(set(r['parts']) == set(bodies) for r in rows))
    result = {'label': label, 'complete_comparable_cohort': full, 'validation_records': len(rows),
              'expected_validation_records': len(required), 'validation_frames': sum(r['frames'] for r in rows),
              'cohort': actual, 'parts': sorted(bodies), 'A_qualified': False}
    if not full:
        return result | {'status': 'incomplete_or_different_reference', 'eligible_for_comparison': False}
    values = [(r, name, part[metric]['distance_quantiles_m']) for r in rows for name, part in r['parts'].items()]
    largest = max(values, key=lambda item: item[2][-1])
    part_max = {body: max(q[-1] for _, name, q in values if name == body) for body in bodies}
    passed = all(r[numeric] is True for r in rows)
    return result | {'status': 'complete', 'implementation_passed': passed, 'eligible_for_comparison': passed,
        'position_max_m': largest[2][-1], 'worst_record_marker_median_m': max(q[1] for _, _, q in values),
        'worst_body': largest[1], 'worst_source': largest[0]['source'],
        'body_max_m': part_max, 'upper_parts_max_m': max((part_max[n] for n in UPPER if n in part_max), default=None)}


def lowest_complete_maximum(candidates):
    eligible = [c for c in candidates if c.get('eligible_for_comparison')]
    if len(eligible) < 2:
        return None
    first = eligible[0]
    if any(c['cohort'] != first['cohort'] or c['parts'] != first['parts'] for c in eligible[1:]):
        return None
    best = min(eligible, key=lambda c: (c['position_max_m'], c['label']))
    return {'label': best['label'], 'position_max_m': best['position_max_m'],
            'upper_parts_max_m': best['upper_parts_max_m'], 'candidate_count': len(eligible),
            'criterion': '相同验证记录及全部身体段上，全身最大位置误差最低的完整固定候选',
            'mixed_candidate': False, 'runtime_selection': False, 'A_qualified': False}


def andy_comparisons(reader, root, specification):
    registration, registration_link = reader.read(specification['registration'])
    output = Path(root)/specification['latest_directory']
    actors = []
    for spec in registration['actors']:
        aid = spec['actor_id']; directory = aid.replace('/', '_')
        row = {'actor_id': aid, 'source': 'Andy 原生 Xsens MVNX', 'candidates': [], 'best': None,
               'latest_label': '固定局部标定 v1', 'latest_status': 'running', 'A_qualified': False,
               'evidence': [], 'original_records': len(spec['records'])}
        latest = output/directory/'result.json'
        if not latest.exists():
            progress = output/directory/'progress.json'
            if progress.exists():
                p, _ = reader.read(progress)
                row['evaluated_records'] = p['records']
            actors.append(row); continue
        doc, link = reader.read(latest); row['evidence'].append(link)
        if doc['status'] != 'fixed_mapping_candidate_evaluated':
            row['latest_status'] = doc['status']; actors.append(row); continue
        source, _ = reader.read(spec['records'][0]['result'])
        bodies = source['definition']['tree']['names']
        records = [reader.read(entry['result'])[0] for entry in doc['records']]
        newest = summarize_candidate(row['latest_label'], records, spec['records'], bodies, 'functional')
        row['candidates'].append(newest); row['latest_status'] = newest['status']; row['latest'] = newest
        # Prefer the latest complete replay, falling back only to the identical
        # frozen reference cohort from an earlier replay; never choose by score.
        for parent in specification['declared_connection_directories']:
            path = Path(root)/parent/directory/'result.json'
            if not path.exists():
                continue
            old, old_link = reader.read(path)
            if not old.get('all_record_definitions_equal') or not all('result' in entry for entry in old['records']):
                continue
            rows = [reader.read(entry['result'])[0] | {'role': entry['role']} for entry in old['records']]
            prior = summarize_candidate('源声明固定连接', rows, spec['records'], bodies, 'declared')
            if prior['complete_comparable_cohort']:
                row['candidates'].append(prior); row['evidence'].append(old_link); break
        row['best'] = lowest_complete_maximum(row['candidates'])
        actors.append(row)
    return {'actors': actors, 'registration': registration_link,
            'metric': '还原到原始 MVNX 身体坐标后，与原始身体段原点位置比较；单位 m',
            'policy': '只对相同验证源、相同帧分母和相同身体段排名；按全身最大误差选整套候选，禁止逐帧或逐部位拼接。不是验收通过线或运行时选择器。',
            'optical_scope': '本表只比较原生 MVNX；光学 CSV 与 C3D 准入各自独立。光学当前 158 条与旧 179 条不是同分母，不参与此排名。',
            'A_qualified': False}
