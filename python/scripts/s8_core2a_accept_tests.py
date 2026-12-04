"""Reconcile every historical test identity; approved skips are never passes."""
import xml.etree.ElementTree as ET
from motiogen.evalkit.alignment.s8_core2a_access import *


def cases(path):return list(ET.parse(path).iter('testcase'))
def key(row):return row.get('classname'),row.get('name')
def passed(row):return not any(row.find(k) is not None for k in ('failure','error','skipped'))


if __name__=='__main__':
    install_guard();dest=OUT/'joint_regression';latest={};history=[]
    receipts=[dest/'pytest_results.xml',dest/'pytest_results_dependency.xml']
    if (dest/'pytest_results_repair.xml').exists():receipts.append(dest/'pytest_results_repair.xml')
    if (dest/'pytest_results_repair_dependency.xml').exists():receipts.append(dest/'pytest_results_repair_dependency.xml')
    if (dest/'pytest_results_repair_remaining.xml').exists():receipts.append(dest/'pytest_results_repair_remaining.xml')
    if (dest/'pytest_results_catalog.xml').exists():receipts.append(dest/'pytest_results_catalog.xml')
    receipts.append(OUT/'tests/unit_v6/results.xml')
    for p in receipts:
        for r in cases(p):
            if r.find('failure') is not None or r.find('error') is not None:history.append(dict(test=key(r),receipt=str(p)))
            latest[key(r)]=r
    expected={key(r) for r in cases(X3/'joint_regression/pytest_results_accepted.xml') if passed(r)}
    assert len(expected)==889
    assert expected<=set(latest),sorted(expected-set(latest))
    assert all(r.find('failure') is None and r.find('error') is None for r in latest.values())
    actual={k for k,r in latest.items() if passed(r)}
    skipped={k:r.find('skipped').get('message','') for k,r in latest.items() if r.find('skipped') is not None}
    external={k:v for k,v in skipped.items() if 'external_lock' in v}
    sealed={k:v for k,v in skipped.items() if 'sealed Han' in v}
    assert len(external)==13 and len(sealed)==3 and len(skipped)==16,skipped
    assert expected-actual==set(external)
    assert all('test_s8_core2a' in k[0] for k in actual-expected)
    front=read(OUT/'tests/frontend_result.json');assert front['counts']['pass']==21 and front['exit_code']==0
    root=ET.Element('testsuites');suite=ET.SubElement(root,'testsuite',name='X4_1_unique',tests=str(len(latest)),failures='0',errors='0',skipped=str(len(skipped)))
    for k in sorted(latest):suite.append(latest[k])
    ET.ElementTree(root).write(dest/'pytest_results_accepted_v2.xml',encoding='utf-8',xml_declaration=True)
    result=dict(unique_passed=len(actual),historical_identities=889,historical_passed=len(expected&actual),new_passed=len(actual-expected),
        sealed_skipped=len(sealed),external_skipped=len(external),skipped=[dict(test=k,reason=v) for k,v in sorted(skipped.items())],
        frontend_passed=21,frontend_skipped=front['counts']['skipped'],prior_failures_repaired=history,
        receipts=[asset(p) for p in receipts+[dest/'pytest_results_accepted_v2.xml']],frontend=asset(OUT/'tests/frontend_result.json'),
        source_test=asset(ROOT/'python/tests/test_s8_core2a.py'))
    write(OUT/'tests/accepted_tests_v2.json',result);print('Unique passed',len(actual),'historical',len(expected&actual),'new',len(actual-expected),'skipped',len(skipped),flush=True)
