#!/usr/bin/env python3
"""Han-only learned X controls; external prediction remains locked."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.learned_cohort import register, reference_case, reference_batch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('command', choices=['register', 'reference-case', 'reference-batch', 'prepare', 'diagnostic-loso', 'diagnostic-fold', 'finish-pilot', 'review', 'audit-record', 'paired-baselines', 'paired-baseline-case', 'squat-events', 'event-rescore', 'expand-references', 'source-layer'])
p.add_argument('--output', required=True)
p.add_argument('--data-root')
p.add_argument('--request')
p.add_argument('--manifest')
p.add_argument('--all-actions', action='store_true')
p.add_argument('--workers', type=int, default=4)
p.add_argument('--reference')
p.add_argument('--records', nargs='+')
p.add_argument('--reference-batch')
p.add_argument('--cv-output')
p.add_argument('--data-output')
p.add_argument('--review')
p.add_argument('--subject')
p.add_argument('--input-audit')
p.add_argument('--common-audit')
p.add_argument('--event-root')
p.add_argument('--prediction-root')
p.add_argument('--kind', choices=['learned','original13'], default='learned')
p.add_argument('--event-scores')
p.add_argument('--baseline-root')
p.add_argument('--source-layer')
p.add_argument('--optical-labels')
a = p.parse_args()
root = data_root(a.data_root)
if not Path(a.output).resolve().is_relative_to(root):
    raise ValueError('Artifacts must remain on external data volume')
if a.command == 'register':
    result = register(root/'outputs/evalkit_x_20261122', a.output)
elif a.command == 'reference-case':
    result = reference_case(json.loads(Path(a.request).read_text()), a.output)
elif a.command == 'reference-batch':
    result = reference_batch(a.manifest, a.output, not a.all_actions, a.workers)
elif a.command == 'prepare':
    from motiogen.evalkit.x.learned_data import prepare
    result = prepare(a.reference, json.loads(Path(a.request).read_text()), a.output,source_layer=a.source_layer)
elif a.command == 'source-layer':
    from motiogen.evalkit.x.han_no_contact import export_source
    result=export_source(json.loads(Path(a.request).read_text()),a.optical_labels,a.output)
elif a.command == 'diagnostic-loso':
    from motiogen.evalkit.x.learned_cv import diagnostic_loso
    result = diagnostic_loso(a.records, a.output, [f's{i:03d}' for i in range(1, 8)], a.workers)
elif a.command == 'diagnostic-fold':
    from motiogen.evalkit.x.learned_cv import diagnostic_fold
    result = diagnostic_fold(a.records, a.output, a.subject)
elif a.command == 'finish-pilot':
    from motiogen.evalkit.x.learned_pipeline import finish_pilot
    if not Path(a.cv_output).resolve().is_relative_to(root):
        raise ValueError('CV artifacts must remain on external volume')
    result = finish_pilot(a.reference_batch, a.output, a.cv_output)
elif a.command == 'audit-record':
    from motiogen.evalkit.x.learned_reference_audit import audit_record
    result = audit_record(a.records[0], a.output)
elif a.command == 'paired-baselines':
    from motiogen.evalkit.x.learned_baselines import run_batch
    result = run_batch(a.records, a.output, a.manifest, a.workers, a.cv_output)
elif a.command == 'paired-baseline-case':
    from motiogen.evalkit.x.learned_baselines import run_case
    result = run_case(a.records[0], a.output, a.manifest)
elif a.command == 'squat-events':
    from motiogen.evalkit.x.squat_events import review_record
    result = review_record(a.reference, a.output)
elif a.command == 'event-rescore':
    from motiogen.evalkit.x.learned_event_scores import run
    result = run(a.data_output, a.prediction_root, a.event_root, a.output, a.kind)
elif a.command == 'expand-references':
    from motiogen.evalkit.x.learned_pipeline import expand_after_baselines
    result = expand_after_baselines(a.manifest, a.output, a.baseline_root, a.workers)
else:
    from motiogen.evalkit.x.learned_review import build
    result = build(a.reference_batch, a.data_output, a.cv_output, a.review, a.input_audit, a.common_audit, a.event_scores, a.event_root)
print(json.dumps({k:v for k,v in result.items() if k not in ['results','cases']}, ensure_ascii=False, allow_nan=False))
