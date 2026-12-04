"""Exact unique test reconciliation; OpenCap restored, six sealed tests skipped."""
import xml.etree.ElementTree as ET
from motiogen.evalkit.alignment.s8_core2b_access import *


def cases(path):return list(ET.parse(path).iter('testcase'))
def key(row):return row.get('classname'),row.get('name')
def passed(row):return not any(row.find(k) is not None for k in ('failure','error','skipped'))


if __name__=='__main__':
    dest=OUT/'joint_regression';latest={};history=[]
    paths=[dest/'pytest_results.xml',dest/'pytest_results_dependency.xml']
    for name in ('repair','repair_dependency','repair_remaining','catalog'):
        p=dest/('pytest_results_'+name+'.xml')
        if p.exists():paths.append(p)
    for p in paths:
        for r in cases(p):
            if r.find('failure') is not None or r.find('error') is not None:history.append(dict(test=key(r),receipt=str(p)))
            latest[key(r)]=r
    prior=DISK/'outputs/20261130_s8_core2a_v3_interior_cone_cv/joint_regression/pytest_results_accepted.xml'
    baseline={key(r):r for r in cases(prior)};expected={k for k,r in baseline.items() if passed(r)};assert len(expected)==1082
    restored={k for k,r in baseline.items() if 'test_opencap_native_optical' in k[0]};assert len(restored)==10
    assert set(baseline)<=set(latest)
    assert all(r.find('failure') is None and r.find('error') is None for r in latest.values())
    actual={k for k,r in latest.items() if passed(r)};assert expected|restored<=actual
    assert all('test_s8_core2b' in k[0] for k in actual-expected-restored)
    skipped={k:r.find('skipped').get('message','') for k,r in latest.items() if r.find('skipped') is not None}
    assert len(skipped)==6 and sum('Grand Challenge' in v for v in skipped.values())==3 and sum('sealed Han' in v for v in skipped.values())==3
    front=read(OUT/'tests/frontend_result.json');assert front['counts']['pass']==21 and front['exit_code']==0
    root=ET.Element('testsuites');suite=ET.SubElement(root,'testsuite',name='S8_Core2b_unique',tests=str(len(latest)),failures='0',errors='0',skipped='6')
    for k in sorted(latest):suite.append(latest[k])
    ET.ElementTree(root).write(dest/'pytest_results_accepted.xml',encoding='utf-8',xml_declaration=True)
    write(OUT/'tests/accepted_tests.json',dict(unique_passed=len(actual),historical_passed=len(expected),restored_OpenCap=len(restored),new_passed=len(actual-expected-restored),
        skipped=[dict(test=k,reason=v) for k,v in sorted(skipped.items())],frontend_passed=21,frontend_skipped=2,prior_failures_repaired=history,
        receipts=[asset(p) for p in paths+[dest/'pytest_results_accepted.xml']],prior_baseline=asset(prior)))
    print('Unique',len(actual),'restored',len(restored),'new',len(actual-expected-restored),'skipped6',flush=True)
