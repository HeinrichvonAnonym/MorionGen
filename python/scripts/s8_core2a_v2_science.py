"""Reconcile paired gold chains, frozen windows and defect statistics."""
from motiogen.evalkit.alignment.s8_core2a_v2_access import *
from s8_core2a_v2_summary import science


if __name__=='__main__':
    install_guard();s=science();write(OUT/'scientific_acceptance.json',s)
    print('Chains',s['propagation'],flush=True)
    print('Defects',{g:{k:dict(AUROC=d['AUROC'],empirical=d['empirical_ROC'],joint_FP=d['combined_geometry_judge_clean_FP'],joint_FN=d['combined_geometry_judge_FN']) for k,d in v['cases'].items()} for g,v in s['defects']['groups'].items()},flush=True)
