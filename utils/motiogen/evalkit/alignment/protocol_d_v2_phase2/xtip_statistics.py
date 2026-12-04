"""Frozen Dev decision thresholds; no regression-cohort quantile fitting."""
import numpy as np
from ..protocol_d_v2_phase1.xtip_statistics import analyze as original
from ..core.s8_core2a_math import auc
from . import *
from .access import clone


def auc_only(rows):
    a=np.array([r['clean'] for r in rows]);b=np.array([r['defect'] for r in rows])
    return dict(n=len(rows),auc=auc(a,b) if len(rows) else None,
        clean_mean=float(a.mean()) if len(rows) else None,defect_mean=float(b.mean()) if len(rows) else None,
        evaluation_windows=[{k:r[k] for k in ('actor','window','clean','defect')} for r in rows])


def apply_frozen_threshold(table,frozen):
    threshold=None if frozen is None else frozen.get('threshold')
    windows=table['evaluation_windows'];a=np.array([r['clean'] for r in windows]);b=np.array([r['defect'] for r in windows])
    return dict(table,threshold=threshold,
        fp=float(np.mean(a>threshold)) if threshold is not None and len(a) else None,
        fn=float(np.mean(b<=threshold)) if threshold is not None and len(b) else None,
        threshold_status='FROZEN_DEV' if threshold is not None else 'UNAVAILABLE_FROZEN_DEV_THRESHOLD',
        regression_threshold_fit=False,loo_fp=None,loo_fn=None,folds=[])


def scoring_registration(run):
    delivery=read(asset(DEV_RUN/'delivery.json'))
    expected=next(r for r in delivery['assets'] if r['path']==str(DEV_RUN/'X_Tip_regression_statistics.json'))
    verify_asset(expected)
    return write_new(run/'xtip_frozen_scoring_registration.json',dict(label=LABEL,
        frozen_Dev_statistics=expected,Dev_acceptance=asset(DEV_RUN/'delivery.json'),
        parameter_changes=0,regression_threshold_fit=False,decision='score > original Dev higher empirical clean95 threshold',
        missing_Dev_threshold='unverifiable; never fit a replacement on regression actors',
        AUROC='same threshold-free paired window discrimination; no actor pseudoreplicates'))


def analyze(run):
    reg=read(asset(run/'xtip_registration.json'));scoring=read(asset(run/'xtip_frozen_scoring_registration.json'))
    frozen=read(scoring['frozen_Dev_statistics'])
    fields=('subset','variant','cohort','case','kernel','metric')
    lookup={tuple(t[k] for k in fields):t for t in frozen['tables']}
    def writer(path,value):
        tables=[]
        for row in value['tables']:
            table=apply_frozen_threshold(row,lookup.get(tuple(row[k] for k in fields)))
            table['subset']='all_registered' if table['subset']=='all12' else table['subset'];tables.append(table)
        value=dict(value,label=LABEL,planned_actor_variants=6,
            planned_routes=2*sum(reg['planned_routes_per_actor'].values()),planned_cases=reg['planned_cases'],
            unavailable_original_cases=reg['planned_cases']-reg['available_cases'],tables=tables,
            threshold='Exact frozen Phase 1 Dev thresholds; score>threshold. No threshold or LOAO refit on regression actors.',
            frozen_scoring=asset(run/'xtip_frozen_scoring_registration.json'),
            heldout_actor_data_used=True,second_blind_test_claim=False,registration=asset(run/'xtip_registration.json'))
        return write_new(path,value)
    return clone(original,write_new=writer,discriminate=auc_only)(run)
