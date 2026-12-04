"""Exact identity reconciliation against the accepted 940-test baseline."""
import xml.etree.ElementTree as ET
from motiogen.evalkit.alignment.s8_core2a_v2_access import *


def cases(path):return list(ET.parse(path).iter('testcase'))
def key(row):return row.get('classname'),row.get('name')
def passed(row):return not any(row.find(k) is not None for k in ('failure','error','skipped'))


if __name__=='__main__':
    install_guard();dest=OUT/'joint_regression';latest={};history=[]
    paths=[dest/'pytest_results.xml',dest/'pytest_results_dependency.xml']
    paths.append(OUT/'tests/unit_v2/results.xml')
    for name in ('repair','repair_dependency','repair_remaining','catalog'):
        p=dest/('pytest_results_'+name+'.xml')
        if p.exists():paths.append(p)
    for p in paths:
        for r in cases(p):
            if r.find('failure') is not None or r.find('error') is not None:history.append(dict(test=key(r),receipt=str(p)))
            latest[key(r)]=r
    baseline={key(r):r for r in cases(V1/'joint_regression/pytest_results_accepted_v2.xml')}
    expected={k for k,r in baseline.items() if passed(r)};assert len(expected)==940
    assert set(baseline)<=set(latest)
    assert all(r.find('failure') is None and r.find('error') is None for r in latest.values())
    actual={k for k,r in latest.items() if passed(r)};assert expected<=actual
    assert all('test_s8_core2a_v2' in k[0] for k in actual-expected)
    skipped={k:r.find('skipped').get('message','') for k,r in latest.items() if r.find('skipped') is not None}
    assert len(skipped)==16 and sum('external_lock' in v for v in skipped.values())==13 and sum('sealed Han' in v for v in skipped.values())==3
    front=read(OUT/'tests/frontend_result.json');assert front['exit_code']==0 and front['counts']['pass']==21
    root=ET.Element('testsuites');suite=ET.SubElement(root,'testsuite',name='S8_Core2a_v2_unique',tests=str(len(latest)),failures='0',errors='0',skipped='16')
    for k in sorted(latest):suite.append(latest[k])
    ET.ElementTree(root).write(dest/'pytest_results_accepted.xml',encoding='utf-8',xml_declaration=True)
    result=dict(unique_passed=len(actual),historical_passed=len(expected),new_passed=len(actual-expected),
        sealed_skipped=3,external_skipped=13,skipped=[dict(test=k,reason=v) for k,v in sorted(skipped.items())],
        frontend_passed=21,frontend_skipped=front['counts']['skipped'],prior_failures_repaired=history,
        receipts=[asset(p) for p in paths+[dest/'pytest_results_accepted.xml']],frontend=asset(OUT/'tests/frontend_result.json'))
    write(OUT/'tests/accepted_tests.json',result);print('Unique passed',len(actual),'new',len(actual-expected),'skipped 16',flush=True)
