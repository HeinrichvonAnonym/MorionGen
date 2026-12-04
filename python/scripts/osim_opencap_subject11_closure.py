"""Approved subject11 source quarantine and scoped recertification, with zero IK."""
from pathlib import Path
import copy
import gzip
import json
import shutil
import sys
import numpy as np
import osim_optical_pilot_support as u
from motiogen.evalkit.alignment.core import certification as cert
from motiogen.evalkit.alignment import opencap_native_tracking as adapter
from motiogen.evalkit.alignment import opencap_native_features as features

OLD = u.ROOT / 'develop_logs/test_runs/20261128_opencap_optical_certificates/run_v1'
FORENSICS = Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics')
ACTOR = 'opencap/subject11'
QUARANTINE = 'squatsAsym1'


def disposition_v2(old, parent, evidence):
    """Keep the original roster; only the explicitly approved record changes role."""
    assert old['original_records'] == 170 and old['original_frames'] == 86582
    actors = []
    for a in old['actors']:
        row = {k: copy.deepcopy(v) for k, v in a.items() if k != 'records'}
        if row['actor_id'] == ACTOR:
            assert set(row['calibration_motions']) == {'squats1', 'walking2'}
            assert QUARANTINE not in row['calibration_motions']
            assert len(row['retained_motions']) == 17 and row['retained_motions'].count(QUARANTINE) == 1
            row['retained_motions'].remove(QUARANTINE)
            row['quarantined_motions'].append(QUARANTINE)
            row['single_quarantine_fraction_original'] = 1 / 17
            row['mandatory_disclosures'] = [s for s in row['mandatory_disclosures'] if not s.startswith('squatsAsym1 layout candidate retained')]
            row['mandatory_disclosures'].append('User-approved squatsAsym1 source quarantine: simultaneous L_thigh1/3 and L_thigh2/4 correspondence, 1414/1414 frames; original walking2+squats1 calibration and all source labels unchanged')
        actors.append(row)
    records = []
    for r in old['records']:
        item = {k: r[k] for k in ('actor_id', 'motion', 'role', 'frames', 'decision')}
        item['original_source_sha256'] = r['source']['sha256']
        if (r['actor_id'], r['motion']) == (ACTOR, QUARANTINE):
            assert r['role'] != 'calibration' and r['frames'] == 1414 and r['decision'] == 'retained'
            item['decision'] = 'single_motion_quarantine'
        records.append(item)
    assert len({(r['actor_id'], r['motion']) for r in records}) == 170
    kept = [r for r in records if r['decision'] == 'retained']
    assert len(kept) == 117 and sum(r['frames'] for r in kept) == 57125
    for previous, current in zip(old['actors'], actors):
        if previous['actor_id'] != ACTOR:
            assert current == {k: v for k, v in previous.items() if k != 'records'}
    return dict(schema='optical-source-disposition-v2', source='OpenCap optical',
        approval='Explicit user approval after b14d30e9 forensics; one source quarantine only',
        parent_disposition=parent, inheritance='All original source metadata and historical decisions are inherited by content hash; records below retain the complete 170-record denominator',
        baseline_commit=u.BASELINE, evidence=evidence, original_records=170, original_frames=86582,
        original_actors=10, retained_actors=old['retained_actors'], excluded_actors=old['excluded_actors'],
        excluded_actor_records=old['excluded_actor_records'], retained_dynamic_records=117,
        retained_frames=57125, single_quarantines=2, original_layout_counts=old['original_layout_counts'],
        records=records, actors=actors, frozen_source_handoff=old['frozen_source_handoff'],
        subject2_status='FAIL retained; no new quarantine or actor exclusion',
        calibration_changed=False, source_labels_changed=False, residual_based_disposition=False,
        ten_percent_is_motion_fraction_not_distance_threshold=True, **u.DENIALS)


def main():
    env = u.environment(); folder = u.OUT / 'opencap_subject11_closure/run_v1'
    assert u.read(u.OUT / 'protection_before.json')['baseline'] == u.BASELINE
    folder.mkdir(parents=True, exist_ok=False)
    dependency = u.dependencies(__file__)
    for ref in dependency['static_graph']:
        p = Path(ref['path']); target = folder / 'implementation' / p.relative_to(u.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, target)
    summary_path = u.ROOT / 'develop_logs/notes/20261128_han_opencap_fail_forensics_summary.json'
    summary = u.read(summary_path)
    finding = next(r for r in summary['opencap_correspondence_hypotheses'] if r['actor'] == ACTOR)
    assert finding['motion'] == QUARANTINE and finding['frames'] == 1414 and finding['winning_fraction'] == 1.
    with gzip.open(finding['evidence']['path'], 'rt') as stream:
        hypothesis = json.load(stream)
    cert.verify_asset(finding['evidence'])
    assert hypothesis['best']['permutation'] == [2, 3, 0, 1, 4]
    assert all(r['best']['permutation'] == [2, 3, 0, 1, 4] for r in hypothesis['separate_calibration_references'])
    parent = u.asset(u.CFG / 'opencap_optical_disposition_v1.json'); old = u.read(parent)
    new = disposition_v2(old, parent, [u.asset(summary_path), finding['evidence']])
    disposition_ref = u.write(u.CFG / 'opencap_optical_disposition_v2.json', new)
    reg = u.read(OLD / 'registration.json'); oldfolder = OLD / 'opencap_subject11'
    actor = next(a for a in new['actors'] if a['actor_id'] == ACTOR)
    rows = [u.read(OLD / 'opencap_subject11/records' / name / 'result.json') for name in actor['retained_motions']]
    refs = [u.asset(OLD / 'opencap_subject11/records' / name / 'result.json') for name in actor['retained_motions']]
    prep = u.read(oldfolder / 'prepared.json'); cal = u.read(prep['calibration']); cfg = reg['config']
    verified = []
    for row in rows:
        for key in ('states', 'iterations', 'ROM', 'native_FK', 'observability_mask', 'prescreen_evidence', 'source_mask'):
            cert.verify_asset(row[key]); verified.append(row[key])
        assert row['model'] == cal['model'] and row['calibration'] == prep['calibration']
        assert row['public_features'] == prep['public_features'] and row['repaired_samples_used'] == 0
        raw = adapter.load_motion(row, cfg)
        with np.load(row['states']['path']) as z:
            assert np.array_equal(z['time'], raw.times)
            assert np.array_equal(np.isfinite(z['marker_residual_m']), raw.reasons == 0)
    assert len(rows) == 16 and sum(r['frames'] for r in rows) == 7688
    assert {r['motion'] for r in rows if r['role'] == 'calibration'} == {'squats1', 'walking2'}
    registration = u.write(folder / 'registration.json', dict(baseline=u.BASELINE, environment=env,
        dependency_audit=dependency, original_registration=u.asset(OLD / 'registration.json'),
        original_prepared=u.asset(oldfolder / 'prepared.json'), source_disposition=disposition_ref,
        evidence=finding['evidence'], retained_frozen_results=refs,
        IK_runs=0, calibration_runs=0, model_bytes_changed=False, original_labels_changed=False, **u.DENIALS))
    scopes = cert.optical_scopes(rows, list(cfg['markers']), cfg['names'], np.array(cal['owners']))
    obs = u.read(oldfolder / 'observability.json')
    obs['records'] = [r for r in obs['records'] if r['motion'] != QUARANTINE]
    obs_ref = u.write(folder / 'observability.json', obs)
    numerical = dict(native_FK_max_m=max(r['native_FK_max_m'] for r in rows),
        native_matrix_max=max(r['native_matrix_max'] for r in rows),
        all_frame_native_FK_count=sum(r['all_frame_native_FK_count'] for r in rows))
    source_ref = u.write(folder / 'source_validation.json', dict(actor_id=ACTOR, records=refs,
        source_disposition=disposition_ref, source_model_and_mask_identity_passed=True,
        reused_native_FK_evidence=[r['native_FK'] for r in rows], numerical=numerical,
        prescreen=prep['prescreen'], verified_frozen_assets=verified, no_residual_based_removal=True,
        disposition_basis='Approved raw-source correspondence evidence; not an IK-residual deletion rule',
        IK_runs=0, calibration_runs=0, **u.DENIALS))
    binding = u.read(oldfolder / 'object.json')
    binding.update(object_id=ACTOR + ':optical:retained_native_tracking_public_ROM_v2',
        source_disposition=disposition_ref, source_validation=source_ref, observability=obs_ref,
        implementation_registration=registration)
    u.write(folder / 'object.json', binding)
    probes, covered = features.validate_binding(binding)
    probe_ref = u.write(folder / 'feature_probes.json', probes)
    contract = u.read(binding['acceptance_contract']); triggers = cert.disclosure_triggers(scopes, contract)
    attribution = []
    for trigger in triggers:
        selected = [r for r in rows if trigger['scope'] == 'retained_all' or r['role'] != 'calibration']
        body = trigger['region']; items = []
        names = [n for n, v in cfg['markers'].items() if body == 'whole' or v['body'] == body]
        for r in selected:
            groups = u.read(r['prescreen_evidence'])['raw_layout']['groups']
            items.append(dict(motion=r['motion'], role=r['role'],
                errors=r['fit_errors_m'] if body == 'whole' else r['regions_m'][body],
                largest_marker_P95=sorted([dict(marker=n, **r['marker_errors_m'][n]) for n in names
                    if r['marker_errors_m'][n]['p95'] is not None], key=lambda x: -x['p95'])[:3],
                original_source_pairs={k: v for b, g in groups.items() if body == 'whole' or b == body for k, v in g['pairs'].items()},
                source=r['source'], source_mask=r['source_mask'], states=r['states']))
        attribution.append(dict(trigger, read_only_attribution_completed=True, motions=items,
            unique_physical_cause_proven=False, source_changed=False, IK_rerun=False))
    attrib = u.write(folder / 'attribution.json', dict(triggers=attribution, mandatory_source_disclosures=actor['mandatory_disclosures'], **u.DENIALS))
    disclosures = dict(threshold_triggers=triggers, source_findings=actor['mandatory_disclosures'],
        attribution=attrib, historical_exposure='Development exposed; not blind validation')
    checks, failures = cert.optical_checks(binding, scopes, probes, numerical, source_ok=True,
        observability_ok=covered, disclosures=disclosures)
    evidence_refs = dict(frozen_model_and_source_scope=[source_ref, disposition_ref, prep['calibration']],
        native_FK_all_frames=[source_ref, *[r['native_FK'] for r in rows]],
        signed_axes_zero_known_states_and_perturbations=[probe_ref, prep['public_features']],
        approved_ROM_asset_and_observability=[obs_ref, binding['feature_policy'], binding['ROM_sets']],
        optical_IK_retained_all=refs,
        optical_IK_retained_noncalibration=[ref for ref, r in zip(refs, rows) if r['role'] != 'calibration'],
        tail_disclosures=[attrib])
    result = cert.issue(folder, binding, checks=checks, failures=failures, evidence_refs=evidence_refs,
        evaluation_fields=dict(retained_motions=actor['retained_motions'], quarantined_motions=actor['quarantined_motions'],
            scopes=scopes, numerical=numerical, feature_probes=probe_ref, disclosures=disclosures,
            attribution=attrib, calibration_geometry_stable=cal['calibration']['geometry_stable'],
            IK_runs=0, calibration_runs=0, reused_frozen_trajectory_records=16))
    retained_others = [u.asset(OLD / a['actor_id'].replace('/', '_') / 'gate.json') for a in old['actors'] if not a['excluded_actor'] and a['actor_id'] != ACTOR]
    for ref in retained_others:
        oldgate = u.read(ref)
        assert oldgate['passed'] == (oldgate['actor_id'] != 'opencap/subject2')
    u.write(folder / 'summary.json', dict(actor_id=ACTOR, result=result, failures=failures, scopes=scopes,
        numerical=numerical, formula_error_deg=probes['formula_max_error_deg'], disclosure_count=len(triggers),
        source_disposition=disposition_ref, other_actor_gates_unchanged=retained_others,
        retained_actor_PASS=5 + int(result['passed']), retained_actor_FAIL=2 - int(result['passed']),
        original_records=170, original_frames=86582, overall_retained_records=117, overall_retained_frames=57125,
        IK_runs=0, calibration_runs=0, **u.DENIALS))
    print(json.dumps(dict(result=result, failures=failures, scopes=scopes, numerical=numerical,
        formula_error_deg=probes['formula_max_error_deg'])), flush=True)


if __name__ == '__main__':
    main()
