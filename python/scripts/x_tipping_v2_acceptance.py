"""Collect unique test identities and full-population scientific invariants."""
import xml.etree.ElementTree as ET
from x_tipping_v2_access import *

def main():
    results={};files=[OUT/'joint_regression/pytest_results.xml',OUT/'joint_regression/pytest_results_dependency.xml',OUT/'tests/new_pytest.xml']
    repairs=sorted((OUT/'joint_regression').glob('pytest_results_repair*.xml'),key=lambda p:p.stat().st_mtime)
    for p in [*files,*repairs]:
        for c in ET.parse(p).iter('testcase'):
            identity=c.get('classname')+'::'+c.get('name');state='failed' if c.find('failure') is not None or c.find('error') is not None else 'skipped' if c.find('skipped') is not None else 'passed';results[identity]=state
    counts={k:sum(v==k for v in results.values()) for k in ('passed','failed','skipped')};skipped=[k for k,v in results.items() if v=='skipped'];failed=[k for k,v in results.items() if v=='failed']
    a=read(OUT/'analysis.json');g=a['geometry'];checks=dict(all_cases=a['completed_cases']==972 and not a['missing'],exact_angles=all(r['angle_error_max_deg']<.1 and r['target_reached']==108 for r in g),
        zero_internal_changes=all(r['internal_change_max']==0 for r in g),no_XML_excess=all(r['XML_excess']==0 for r in g),zero_added_rotation_jump_at_1e10=all(r['rotation_jump_max_deg']<1e-10 for r in g),
        all22_native_rigid_at_1e12=all(r['all22_rigid_max_m']<1e-12 for r in g),native_FK_at_1e12=all(r['fk_max_m']<1e-12 for r in g),global_min_preserved_at_1e12=all(r['minimum_height_max_error_m']<1e-12 for r in g),
        full_coverage_over_90pct=a['coverage']['minimum_ratio']>.9,physical_constraints_zero=all(r['all_zero'] and r['missing_frames']==0 for r in a['constraints'].values()),native_failures_zero=a['native_failure_frames']==0,
        pytest=counts['failed']==0 and counts['skipped']==3 and len(results)==1425,
        frontend=read(OUT/'tests/frontend_result.json')['counts']['pass']==25,
        HTML=read(OUT/'tests/html_check.json')['exit_code']==0)
    receipt=dict(unique_pytest=len(results),counts=counts,skips=skipped,failures=failed,pytest_receipts=[asset(p) for p in [*files,*repairs]],new_tests=50,expected_existing=1375,checks=checks,all_pass=all(checks.values()),scientific_monotonicity=a['monotonicity'],scope='All historical accepted identities, external fixtures restored by user authorization; only three permanent Han payload tests skipped. COM monotonicity on motion data is reported independently, not used to exclude samples.')
    write(OUT/'tests/acceptance.json',receipt);print(counts,checks,flush=True)
    if not receipt['all_pass']:raise SystemExit(1)
if __name__=='__main__':main()
