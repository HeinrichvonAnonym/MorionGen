"""Merge explicit repair receipts by test identity, retaining failure history."""
import xml.etree.ElementTree as ET
from motiogen.evalkit.alignment.s8_core1_access import OUT, DISK, ROOT, read, write, asset, install_guard


def cases(path):return list(ET.parse(path).iter('testcase'))
def key(r):return r.get('classname'),r.get('name')
def passed(r):return not any(r.find(k) is not None for k in ('failure','error','skipped'))


if __name__=='__main__':
    install_guard();dest=OUT/'joint_regression';latest={};history=[]
    names=['pytest_results.xml','pytest_results_dependency.xml']
    if (dest/'pytest_results_repair.xml').exists():names.append('pytest_results_repair.xml')
    for name in names:
        p=dest/name
        for r in cases(p):
            if r.find('failure') is not None or r.find('error') is not None:history.append(dict(test=key(r),receipt=str(p)))
            latest[key(r)]=r
    unit=OUT/'tests/unit_final_v2/unit.xml'
    if not unit.exists():unit=OUT/'tests/unit_final/unit.xml'
    if unit.exists():
        for r in cases(unit):latest[key(r)]=r
    prior=DISK/'outputs/20261129_s8_prep_part2_han_k2_stress/joint_regression'
    expected={key(r) for name in ('pytest_results.xml','pytest_results_dashboard.xml') for r in cases(prior/name) if passed(r)}
    actual={k for k,r in latest.items() if passed(r)}
    assert len(expected)==832
    assert expected<=actual,sorted(expected-actual)
    assert all(r.find('failure') is None and r.find('error') is None for r in latest.values())
    assert all('test_s8_core1' in k[0] for k in actual-expected)
    root=ET.Element('testsuites');suite=ET.SubElement(root,'testsuite',name='X3_scoped_unique',tests=str(len(latest)),failures='0',errors='0',
        skipped=str(sum(r.find('skipped') is not None for r in latest.values())))
    for k in sorted(latest):suite.append(latest[k])
    ET.ElementTree(root).write(dest/'pytest_results_accepted.xml',encoding='utf-8',xml_declaration=True)
    write(dest/'accepted_tests.json',dict(unique_passed=len(actual),baseline_unique_passed=len(expected),new_unique_passed=len(actual-expected),
        skipped=sum(r.find('skipped') is not None for r in latest.values()),prior_failures_repaired=history,
        receipts=[asset(dest/n) for n in [*names,'pytest_results_accepted.xml']]+([asset(unit)] if unit.exists() else []),
        source_test=asset(ROOT/'python/tests/test_s8_core1.py')))
    print('Unique accepted:',len(actual),'baseline:',len(expected),'new:',len(actual-expected),flush=True)
