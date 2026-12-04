"""Paired rerun of the 14 schema-corrected OmniControl D routes, same solver."""
from pathlib import Path
import xml.etree.ElementTree as ET
import argparse
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from s7_launch import launch
ROOT=Path(__file__).resolve().parents[2]

def main(rig=False):
    pref=asset(ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v1.json');cfg=read(pref);out=Path(cfg['output_root']);dest=out/('rig_fits' if rig else 'codec_fits');dest.mkdir()
    testpath=out/('rig_tests.xml' if rig else 'format_tests_v2.xml');stage=out/('rig_correction' if rig else 'format_completion')
    tests=ET.parse(testpath).getroot()
    assert all(int(s.get(k,'0'))==0 for s in tests.iter('testsuite') for k in ('errors','failures','skipped'))
    converted=read(asset(stage/'conversion_acceptance.json'));assert converted['conversion_gate_passed']
    probe=read(asset(stage/'publisher_equations_probe.json'));assert probe['passed']
    gate=read(asset(out/'verified_B/stage1_gate.json'))
    gate.update(format_acceptance=asset(stage/'conversion_acceptance.json'),format_tests=asset(testpath),
        codec_equations=asset(stage/'publisher_equations_probe.json'),runtime_implementation=[asset(r['path']) for r in gate['runtime_implementation']])
    gate=write_new(dest/'stage1_gate.json',gate);caps=read(asset(out/'capabilities_verified.json'));groups=[]
    for actor in cfg['actors']:
        records=[read(r) for r in converted['records'] if read(r)['actor_id']==actor and read(r)['route'] in converted['changed_routes']]
        if not records:continue
        for arm in ('B','C'):
            cap=next(r['capability'] for r in caps['entries'] if r['actor_id']==actor and r['arm']==arm);refs=[]
            for row in records:
                job=dict(schema='s7-D-only-job-v1',route=row['route'],actor_id=actor,window_id=row['window_id'],method=row['method'],arm=arm,
                    D=row['D'],capability=cap,protocol=pref,output=str(dest/'fits'/arm/row['route']))
                refs.append(write_new(dest/'jobs'/(arm+'_'+row['route']+'.json'),job))
            groups.append(dict(actor_id=actor,arm=arm,jobs=refs))
    assert sum(len(g['jobs']) for g in groups)==(224 if rig else 28)
    plan=write_new(dest/'fit_execution_plan.json',dict(schema='s7-D-only-execution-v1',stage1_gate=gate,protocol=pref,
        output_root=str(dest),workers=4,groups=groups,attempt=1))
    launch(plan)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rig',action='store_true');main(p.parse_args().rig)
