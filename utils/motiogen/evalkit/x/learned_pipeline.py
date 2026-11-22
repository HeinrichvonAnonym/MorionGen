"""Durable small-cohort preparation, following independent reference workers."""
import json
from pathlib import Path
import time

from .common import save_json, sha256
from .learned_data import prepare
from .learned_cv import diagnostic_loso


def expand_after_baselines(manifest, output, baseline_root, workers=4):
    """Queue the already source-selected references without oversubscribing ours."""
    from .learned_cohort import reference_batch
    manifest,output,baseline_root=map(Path,(manifest,output,baseline_root))
    save_json(output.with_suffix('.waiting.json'),dict(status='queued_after_own_paired_baseline_batch',
              manifest_sha256=sha256(manifest),baseline_index=str(baseline_root/'index.json'),workers=workers,
              no_prediction_based_case_selection=True))
    receipt=baseline_root/'index.json'
    while not receipt.exists() or json.loads(receipt.read_text())['status']!='paired_baseline_batch_complete':
        time.sleep(10)
    return reference_batch(manifest,output,pilot=False,workers=workers)


def finish_pilot(reference_batch, data_output, cv_output):
    reference_batch, data_output, cv_output = map(Path, (reference_batch, data_output, cv_output))
    data_output.mkdir(parents=True, exist_ok=True)
    expected = 7
    results = {}
    while len(results) < expected:
        for i in range(expected):
            if i in results:
                continue
            dest = data_output/f'{i:02d}'
            existing = dest/'record.json'
            if existing.exists():
                results[i] = dict(index=i, status='prepared', path=str(dest), receipt_sha256=sha256(existing))
                continue
            receipt = reference_batch/f'{i:02d}/case.json'
            if not receipt.exists():
                continue
            row = json.loads(receipt.read_text())
            if row['status'] != 'reference_diagnostic_complete_not_qualified':
                results[i] = dict(index=i, status='reference_failure_retained', error=row.get('error'), path=str(receipt))
                continue
            try:
                prepare(row['reference'], row, dest)
                results[i] = dict(index=i, status='prepared', path=str(dest), receipt_sha256=sha256(dest/'record.json'))
            except Exception as exc:
                results[i] = dict(index=i, status='preparation_failure_retained', error=type(exc).__name__+': '+str(exc), path=str(dest))
                save_json(data_output/f'failure_{i:02d}.json', results[i])
        save_json(data_output/'index.json', dict(status='preparing' if len(results) < expected else 'preparation_complete',
                  expected=expected, results=[results[i] for i in sorted(results)], formal_qualification=False))
        if len(results) < expected:
            batch_index = reference_batch/'index.json'
            if batch_index.exists() and json.loads(batch_index.read_text())['status'] == 'complete':
                for i in range(expected):
                    if i not in results:
                        results[i] = dict(index=i, status='missing_reference_receipt_pipeline_failure')
            else:
                time.sleep(10)
    if any(r['status'] != 'prepared' for r in results.values()):
        result = dict(status='CV_not_started_required_subjects_missing', results=list(results.values()), formal_qualification=False)
        save_json(data_output/'index.json', result)
        return result
    return diagnostic_loso([results[i]['path'] for i in sorted(results)], cv_output, [f's{i:03d}' for i in range(1,8)])
