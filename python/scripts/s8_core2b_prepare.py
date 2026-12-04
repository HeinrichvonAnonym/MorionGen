"""Member-level ledger and content pins before native confirmation execution."""
import re
from pathlib import Path
import sys
import os
import xml.etree.ElementTree as ET
import numpy as np
import scipy
from motiogen.evalkit.alignment.s8_core2b_source import *
from motiogen.evalkit.alignment.s8_core2b_access import FLAGS


def main():
    s=SourceArchive();records=[];models={};rows=roster()
    for row in rows:
        if not formal(row):continue
        actor=row['actor_id'];sid=actor.split('/')[1];motion=row['motion'];prefix='LabValidation_withoutVideos/'+sid+'/'
        if sid not in models:
            metadata=s.save(prefix+'sessionMetadata.yaml');txt=metadata.read_text()
            models[sid]=dict(actor_id=actor,mass_kg=float(re.search(r'^mass_kg: ([\d.]+)',txt,re.M)[1]),height_m=float(re.search(r'^height_m: ([\d.]+)',txt,re.M)[1]),metadata=asset(metadata))
        sources={}
        for label,path in dict(ik='OpenSimData/Mocap/IK/'+motion+'.mot',ik_setup='OpenSimData/Mocap/IK/'+motion+'_setup_ik.xml',loads='OpenSimData/Mocap/ID/'+motion+'_setup_externalLoads.xml',id_setup='OpenSimData/Mocap/ID/'+motion+'_setup_id.xml',force='ForceData/'+motion+'_forces.mot',trc='MarkerData/Mocap/'+motion+'.trc').items():
            sources[label]=asset(s.save(prefix+path))
        model_name=ET.parse(sources['ik_setup']['path']).findtext('.//model_file').replace('\\','/').split('/')[-1]
        model=asset(s.save(prefix+'OpenSimData/Mocap/Model/'+model_name))
        if 'model' in models[sid] and models[sid]['model']!=model:raise ValueError('multiple_source_paired_models')
        models[sid]['model']=model
        if sources['trc']['sha256']!=row['original_source_sha256']:raise ValueError('disposition_source_hash_changed')
        condition=re.sub(r'\d+$','',motion);family='DJ' if condition.startswith('DJ') else condition
        records.append(dict(actor_id=actor,subject=sid,motion=motion,condition=family,variant=condition,source_optical_frames=row['frames'],sources=sources,model=model))
    archive=asset(ARCHIVE);checksum=(ARCHIVE.parent.parent/'SHA256SUMS').read_text()
    if archive['sha256'] not in checksum:raise ValueError('publisher_archive_checksum_mismatch')
    inputs=[archive,asset(DISPOSITION),asset(ROOT/'config/evalkit_osim_alignment_v1/s8_core2b_source_protocol_v1.json')]
    inputs += [asset(Path('/home/heinrich/MorionGen/config/evalkit_x_20261122')/n) for n in ('protocol.json','source_capabilities.json')]
    inputs+=list({r['path']:r for r in [ref for row in records for ref in row['sources'].values()]+[m['model'] for m in models.values()]+[m['metadata'] for m in models.values()]}.values())
    for row in rows:
        if formal(row):status='formal_dynamic'
        elif row['motion'].startswith('static'):status='static_unpaired_IK'
        elif row['actor_id']=='opencap/subject2':status='historical_FAIL_subject2'
        else:status=row['decision']
        row['X4_2_disposition']=status
    assert len(rows)==170 and len(records)==94 and len(models)==6
    write(OUT/'member_reads.json',s.receipts)
    write(OUT/'registration.json',dict(schema='s8-core2b-registration-v1',records=records,models=list(models.values()),ledger=rows,inputs=inputs,freeze_lock=asset(OUT/'frozen_manifest_lock.json'),member_reads=asset(OUT/'member_reads.json'),**FLAGS))
    import opensim
    opensim.Logger.removeFileSink()
    write(OUT/'environment.json',dict(python=sys.version,executable=sys.executable,numpy=np.__version__,scipy=scipy.__version__,opensim=opensim.__version__,threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}))
    print('registered',len(rows),len(records),len(models),archive['sha256'],flush=True)


if __name__=='__main__':main()
