#!/usr/bin/env python3
"""Independent X command line; use the environment appropriate to each adapter."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root, identity, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('acquire-laas')
    p = sub.add_parser('acquire-grouvel')
    p = sub.add_parser('acquire-han');p.add_argument('--subjects',nargs='+',default=[f's{i:03d}' for i in range(1,8)]);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--modality',choices=['c3d','force'],default='c3d')
    p = sub.add_parser('audit-c3d'); p.add_argument('--dataset', required=True); p.add_argument('--source', required=True); p.add_argument('--output', required=True)
    p = sub.add_parser('inventory-han'); p.add_argument('--output', required=True)
    p = sub.add_parser('audit-han-force');p.add_argument('--output',required=True)
    p = sub.add_parser('audit-han-measurement');p.add_argument('--inventory',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--limit',type=int)
    p = sub.add_parser('inventory-han-raw');p.add_argument('--b3d-inventory',required=True);p.add_argument('--output',required=True)
    p = sub.add_parser('inventory-opencap'); p.add_argument('--output', required=True); p.add_argument('--limit', type=int)
    p = sub.add_parser('audit-b3d-processing');p.add_argument('--inventory',required=True);p.add_argument('--output',required=True)
    p = sub.add_parser('export-han'); p.add_argument('--source', required=True); p.add_argument('--trial', type=int, required=True); p.add_argument('--output', required=True)
    p.add_argument('--pass-index',type=int,default=0);p.add_argument('--processing-audit')
    p = sub.add_parser('export-han-model');p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p = sub.add_parser('gold-baseline'); p.add_argument('--source', required=True); p.add_argument('--output', required=True)
    p.add_argument('--differentiation',choices=['five_point_polynomial','legacy_gradient2'],default='five_point_polynomial')
    p = sub.add_parser('joint-baseline');p.add_argument('--source',required=True);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True)
    p = sub.add_parser('calibrate-reference');p.add_argument('--model',required=True);p.add_argument('--static-c3d',required=True);p.add_argument('--output',required=True)
    p.add_argument('--window-evidence')
    p = sub.add_parser('fit-reference');p.add_argument('--calibration',required=True);p.add_argument('--source-c3d',required=True);p.add_argument('--output',required=True)
    p.add_argument('--root-policy',choices=['free','optical_cluster'],default='free')
    p = sub.add_parser('reference-batch');p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=3)
    p = sub.add_parser('process-reference');p.add_argument('--reference-ik',required=True);p.add_argument('--output',required=True)
    p = sub.add_parser('native-total-baseline');p.add_argument('--reference',required=True);p.add_argument('--output',required=True)
    p = sub.add_parser('han-method-pilot');p.add_argument('--reference',required=True);p.add_argument('--measurement-audit',required=True);p.add_argument('--native',required=True);p.add_argument('--output',required=True)
    p.add_argument('--case-registration')
    p.add_argument('--sole-regions')
    p.add_argument('--prepare-only',action='store_true')
    p = sub.add_parser('build-sole-regions');p.add_argument('--reference',required=True);p.add_argument('--output',required=True)
    p = sub.add_parser('han-method-diagnostics');p.add_argument('--pilot',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True);p.add_argument('--review',required=True)
    p.add_argument('--scores')
    p = sub.add_parser('rescore-han-pilot');p.add_argument('--pilot',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True)
    p = sub.add_parser('audit-contact-model');p.add_argument('--pilot',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True)
    p.add_argument('--alternative-regions');p.add_argument('--marker-hull',action='store_true')
    p = sub.add_parser('predict'); p.add_argument('--reference', required=True); p.add_argument('--contacts', required=True); p.add_argument('--output', required=True)
    p.add_argument('--dataset',required=True);p.add_argument('--height',type=float,required=True);p.add_argument('--candidate',required=True)
    p.add_argument('--weight',type=float,default=0.);p.add_argument('--freeze-root',required=True);p.add_argument('--joint-map')
    p = sub.add_parser('select-han');p.add_argument('--inventory',required=True);p.add_argument('--candidates',required=True);p.add_argument('--output',required=True)
    p = sub.add_parser('develop-han');p.add_argument('--inventory',required=True);p.add_argument('--output',required=True)
    p = sub.add_parser('score');p.add_argument('--reference',required=True);p.add_argument('--prediction',required=True);p.add_argument('--spec',required=True);p.add_argument('--output',required=True)
    p.add_argument('--dataset',required=True);p.add_argument('--bw',type=float,required=True);p.add_argument('--height',type=float,required=True);p.add_argument('--freeze-root',required=True)
    p = sub.add_parser('review-case');p.add_argument('--source',required=True);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True);p.add_argument('--prediction')
    args = parser.parse_args(); root = data_root(args.data_root)
    if args.command in ('export-han','export-han-model','gold-baseline','joint-baseline','predict','audit-han-force','develop-han','calibrate-reference','fit-reference','process-reference','native-total-baseline','han-method-pilot','han-method-diagnostics','reference-batch','rescore-han-pilot','build-sole-regions','audit-contact-model') and not Path(args.output).resolve().is_relative_to(root):
        raise ValueError('Large reference/load/ID artifacts must be under the configured external data root')
    if args.command == 'acquire-grouvel':
        from motiogen.evalkit.x.acquisition import acquire_grouvel, AccessRequired, access_report
        try:
            print(acquire_grouvel(root)); return 0
        except AccessRequired:
            report = ROOT/'develop_logs/notes/20261122_x_access_required.html'
            access_report(report, [dict(dataset='Grouvel 2023', landing='https://yareta.unige.ch/archives/e72b9ec2-d097-45ac-8126-d04035407f51', reason='请在官方页面确认登录或许可要求')])
            print(json.dumps(dict(status='access_required', html=str(report)), ensure_ascii=False)); return 2
    if args.command == 'acquire-han':
        from motiogen.evalkit.x.acquisition import acquire_han
        result=acquire_han(root,args.subjects,args.workers,args.modality);print(json.dumps(result,ensure_ascii=False))
        return 2 if any(r['status']=='access_required' for r in result) else int(any(r['status']=='acquisition_failure' for r in result))
    if args.command == 'acquire-laas':
        from motiogen.evalkit.x.acquisition import download, extract_tar, AccessRequired, access_report
        from motiogen.evalkit.x.common import protocol
        for source in protocol()['downloads']['sources']:
            try:
                base = root/'datasets/laas_parkour_v1'
                archive = download(source['url'], base/'archives'/source['name'], source['bytes'])
                out = base/'raw'/source['name'].split('.')[0]
                if not (out/'extraction.json').exists(): extract_tar(archive, out)
            except AccessRequired:
                report = ROOT/'develop_logs/notes/20261122_x_access_required.html'
                access_report(report, [dict(dataset='LAAS Parkour', landing='https://gepettoweb.laas.fr/parkour/', reason='请检查官方访问许可或登录要求')])
                print(json.dumps(dict(status='access_required', html=str(report)), ensure_ascii=False)); return 2
        return 0
    if args.command == 'audit-c3d':
        from motiogen.evalkit.x.c3d_audit import audit
        result = audit(args.source, args.output, args.dataset)
        print(json.dumps({k:v for k,v in result.items() if k != 'records'}, ensure_ascii=False)); return 0
    if args.command == 'inventory-han':
        from motiogen.evalkit.x.han import inventory
        r = inventory(root/'datasets/addbiomechanics_v1/files', args.output)
        print(json.dumps(dict(segments=r['segments'], original_records=r['original_records']))); return 0
    if args.command == 'audit-han-force':
        from motiogen.evalkit.x.han_force import convert
        print(json.dumps(convert(root/'datasets/groundlink_v1/force_raw',args.output,root/'datasets/groundlink_v1/metadata')));return 0
    if args.command == 'audit-han-measurement':
        from motiogen.evalkit.x.han_measurement import audit
        print(json.dumps(audit(args.inventory,root/'datasets/groundlink_v1/raw',args.output,args.workers,args.limit)));return 0
    if args.command == 'inventory-han-raw':
        from motiogen.evalkit.x.han import raw_inventory
        r=raw_inventory(root/'datasets/groundlink_v1/raw',args.b3d_inventory,args.output)
        print(json.dumps({k:v for k,v in r.items() if k not in ['inventory','missing_provided_reference_originals']}));return 0
    if args.command == 'inventory-opencap':
        from motiogen.evalkit.x.opencap import inventory
        r = inventory(root/'datasets/opencap_labvalidation_v1/files/LabValidation_withoutVideos.zip', args.output, args.limit)
        print(json.dumps({k:v for k,v in r.items() if k != 'inventory'},ensure_ascii=False)); return 0
    if args.command == 'audit-b3d-processing':
        from motiogen.evalkit.x.b3d_metadata import audit
        inventory=json.loads(Path(args.inventory).read_text());out=Path(args.output);rows=[]
        for source in inventory['files']:
            if not source['bytes']:continue
            source_path=root/'datasets/addbiomechanics_v1/files'/source['path']
            try:
                result=audit(source_path,out/(source_path.stem+'.json'))
                rows.append(dict(file=source['path'],metadata=str(out/(source_path.stem+'.json')),status='read'))
            except Exception as exc:
                rows.append(dict(file=source['path'],status='metadata_pipeline_failure',reason=type(exc).__name__+': '+str(exc)))
        save_json(out/'index.json',dict(files=rows));print(json.dumps(dict(audited_files=len(rows))));return 0
    if args.command == 'export-han':
        from motiogen.evalkit.x.han import export_trial
        r = export_trial(args.source, args.trial, args.output,args.pass_index,args.processing_audit); print(json.dumps({k:v for k,v in r.items() if k != 'source_missing_grf_reasons'})); return 0
    if args.command == 'export-han-model':
        from motiogen.evalkit.x.han import export_model
        print(json.dumps(export_model(args.source,args.output),ensure_ascii=False));return 0
    if args.command == 'gold-baseline':
        from motiogen.evalkit.x.baseline import run
        print(json.dumps(run(args.source, args.output,args.differentiation), ensure_ascii=False)); return 0
    if args.command == 'joint-baseline':
        from motiogen.evalkit.x.joint_baseline import run
        print(json.dumps(run(args.source,args.baseline,args.output),ensure_ascii=False));return 0
    if args.command == 'calibrate-reference':
        from motiogen.evalkit.x.reference_ik import calibrate
        if Path(args.output).exists():raise FileExistsError('Preserve reference calibration versions')
        try:result=calibrate(args.model,args.static_c3d,args.output,args.window_evidence)
        except Exception as exc:
            save_json(Path(args.output)/'failure.json',dict(status='reference_calibration_failure',error=type(exc).__name__+': '+str(exc)))
            raise
        print(json.dumps({k:result[k] for k in ['status','optical_markers','selected_frames','mechanics_unchanged','elapsed_s']},ensure_ascii=False));return 0
    if args.command == 'fit-reference':
        if args.root_policy=='optical_cluster':from motiogen.evalkit.x.reference_optical_root import fit
        else:from motiogen.evalkit.x.reference_ik import fit
        if Path(args.output).exists():raise FileExistsError('Preserve reference reconstruction versions')
        try:result=fit(args.calibration,args.source_c3d,args.output)
        except Exception as exc:
            save_json(Path(args.output)/'failure.json',dict(status='reference_ik_failure',error=type(exc).__name__+': '+str(exc)))
            raise
        print(json.dumps({k:result[k] for k in ['status','frames','optical_markers','body_marker_rms_m','head_in_torso_marker_rms_m','elapsed_s']},ensure_ascii=False));return 0
    if args.command == 'process-reference':
        from motiogen.evalkit.x.reference_processing import process
        result=process(args.reference_ik,args.output);print(json.dumps(dict(status=result['qualification'],original_id=result['original_id'])));return 0
    if args.command == 'reference-batch':
        from motiogen.evalkit.x.reference_batch import run
        print(json.dumps(run(args.manifest,args.output,args.workers,root)));return 0
    if args.command == 'native-total-baseline':
        from motiogen.evalkit.x.native_total_baseline import run
        result=run(args.reference,args.output);print(json.dumps({k:result[k] for k in ['status','frames','force_closure_vector_rms_bw']}));return 0
    if args.command == 'predict':
        from motiogen.evalkit.x.experiment import predict
        if Path(args.output).exists() and any(Path(args.output).iterdir()):
            raise FileExistsError('Preserve previous prediction/failure versions; use a new directory')
        try:
            result=predict(args.reference,args.contacts,args.output,args.dataset,args.height,args.candidate,args.weight,args.freeze_root,args.joint_map)
        except Exception as exc:
            save_json(Path(args.output)/'failure.json',dict(status='pipeline_failure',dataset=args.dataset,
                candidate=args.candidate,weight=args.weight,reference=args.reference,contacts=args.contacts,
                error=type(exc).__name__+': '+str(exc),identity=identity()))
            raise
        print(json.dumps(result,ensure_ascii=False));return 0
    if args.command == 'han-method-pilot':
        from motiogen.evalkit.x.han_method_pilot import run
        if Path(args.output).exists():raise FileExistsError('Preserve prior development pilot results and failures')
        try:result=run(args.reference,args.measurement_audit,args.native,args.output,args.case_registration,args.sole_regions,args.prepare_only)
        except Exception as exc:
            save_json(Path(args.output)/'failure.json',dict(status='development_diagnostic_not_completed',error=type(exc).__name__+': '+str(exc),
                reference=args.reference,measurement_audit=args.measurement_audit,native=args.native,
                formal_original_record_denominator_must_not_change=True,identity=identity()))
            raise
        print(json.dumps(result));return 0
    if args.command == 'build-sole-regions':
        from motiogen.evalkit.x.sole_geometry import build
        print(json.dumps(build(args.reference,args.output)));return 0
    if args.command == 'han-method-diagnostics':
        from motiogen.evalkit.x.han_method_diagnostics import run
        print(json.dumps(run(args.pilot,args.reference,args.output,args.review,args.scores)));return 0
    if args.command == 'rescore-han-pilot':
        from motiogen.evalkit.x.pilot_rescore import run
        print(json.dumps(run(args.pilot,args.reference,args.output)));return 0
    if args.command == 'audit-contact-model':
        from motiogen.evalkit.x.contact_audit import run
        print(json.dumps(run(args.pilot,args.reference,args.output,args.alternative_regions,args.marker_hull)));return 0
    if args.command == 'select-han':
        from motiogen.evalkit.x.selection import subject_cv
        inventory=json.loads(Path(args.inventory).read_text())['inventory']
        candidates=json.loads(Path(args.candidates).read_text())['candidates']
        save_json(args.output,subject_cv(inventory,candidates));return 0
    if args.command == 'develop-han':
        from motiogen.evalkit.x.han_development import run
        result=run(args.inventory,args.output)
        print(json.dumps(dict(status=result['status'],method=result['method'],visual_status=result['visual_status'])));return 0
    if args.command == 'score':
        from motiogen.evalkit.x.evaluate import run
        result=run(args.reference,args.prediction,args.spec,args.output,args.dataset,args.bw,args.height,args.freeze_root)
        print(json.dumps(dict(pass_numerical=result['pass_numerical'],failures=result['failures']),ensure_ascii=False));return 0
    if args.command == 'review-case':
        from motiogen.evalkit.x.review import case
        print(case(args.source,args.baseline,args.output,args.prediction));return 0


if __name__ == '__main__':
    raise SystemExit(main())
