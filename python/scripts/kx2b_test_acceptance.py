"""Deduplicate all prior identities, restored Han tests and new boundary tests."""
import argparse
from pathlib import Path
from motiogen.evalkit.alignment.kx2b_access import OUT,write
from kx2b_report import test_summary

SOURCES=['joint_regression/pytest_results.xml','joint_regression/pytest_results_dependency.xml',
         'joint_regression/pytest_results_repair.xml','joint_regression/pytest_results_catalog.xml','tests/kx2b_units.xml']

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--extra',action='append',default=[]);p.add_argument('--receipt',default='final_acceptance.json');a=p.parse_args()
    if Path(a.receipt).name!=a.receipt:raise ValueError('receipt_basename_only')
    proof=test_summary(SOURCES+a.extra);write(OUT/'tests'/a.receipt,proof)
    print('unique pytest:',proof['unique_passed'],'restored Han:',len(proof['restored_Han_tests']),'new:',proof['new_passed'],'frontend:',proof['frontend_passed'],flush=True)
