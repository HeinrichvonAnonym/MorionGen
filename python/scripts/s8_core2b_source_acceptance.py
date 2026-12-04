"""Independent source bindings, archive member whitelist and clock risk audit."""
import xml.etree.ElementTree as ET
import numpy as np
from motiogen.evalkit.alignment.s8_core2b_access import *
from motiogen.evalkit.alignment.s8_core2b_source import table


def basename(s):return s.strip().replace('\\','/').split('/')[-1]


def main():
    reg=read(OUT/'registration.json');rows=[]
    history=read(OUT/'historical_clock_metadata.json');old=[r for r in history['rows'] if r.get('source_clock_representation_control')]
    for r in reg['records']:
        require_subject(int(r['subject'][7:]));s=r['sources'];ik=ET.parse(s['ik_setup']['path']);loads=ET.parse(s['loads']['path']);idt=ET.parse(s['id_setup']['path'])
        bindings=dict(ik_model=basename(ik.findtext('.//model_file')),ik_markers=basename(ik.findtext('.//marker_file')),external_data=basename(loads.findtext('.//datafile')),source_ID_model=basename(idt.findtext('.//model_file')))
        assert bindings['ik_model']==Path(r['model']['path']).name
        assert bindings['ik_markers']==Path(s['trc']['path']).name
        assert bindings['external_data']==Path(s['force']['path']).name
        c,v,_=table(Path(s['force']['path']).read_bytes());channels={}
        for prefix in ('L','R','3'):
            if prefix+'_ground_force_vy' not in c:continue
            y=v[:,c.index(prefix+'_ground_force_vy')];channels[prefix]=dict(native_samples=len(y),negative_normal_samples=int((y<0).sum()),max_normal_N=float(y.max()),all_zero=bool(np.all(y==0)),processed_zero_samples=int((y==0).sum()))
        rows.append(dict(subject=r['subject'],motion=r['motion'],bindings=bindings,channels=channels))
    original=read(OUT/'member_reads.json');allowed={r['member'] for r in original};violations=[];n=0
    for p in (OUT/'logs').glob('zip_members_*.jsonl'):
        for line in p.read_text().splitlines():
            x=json.loads(line);n+=1
            if not x['regression'] and x['member'] not in allowed:violations.append(x)
    assert not violations
    formal={(r['subject']+':'+r['motion']) for r in reg['records']}
    write(OUT/'source_acceptance.json',dict(exact_source_bindings=rows,original_archive_reads=len(original),unique_original_members=len(allowed),member_guard_reads=n,member_violations=violations,
        historical_clock_quantization_records=old,historical_quantization_records_in_formal_cohort=[r['original_id'] for r in old if r['original_id'] in formal],historical_clock_count=len(old),
        history_metadata_source=history['source'],excluded_subject_or_quarantine_payload_decodes=0,
        interpretation='ZIP-level compressed archive SHA reads the authorized archive as an opaque file; uncompressed member access is separately whitelisted. Historical aggregate clock metadata covers170 rows but no excluded actor arrays/models/TRCs were decoded.',**FLAGS))
    print('source bindings',len(rows),'historical quantized',len(old),'formal',len([r for r in old if r['original_id'] in formal]),flush=True)


if __name__=='__main__':main()
