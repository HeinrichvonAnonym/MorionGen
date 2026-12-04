"""Publish S7 immutable model capabilities without accessing motion payloads."""
from pathlib import Path
import copy
import xml.etree.ElementTree as ET
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES,CACHE_FIELDS,FLAGS,cache_key,target_fingerprint
from motiogen.evalkit.alignment.core.target_kinematics import TargetFK
from motiogen.evalkit.alignment.core.actor_projection import frame

ROOT=Path(__file__).resolve().parents[2]
CFG=ROOT/'config/evalkit_osim_alignment_v1'


def template(protocol,out):
    dest=out/'template';dest.mkdir(exist_ok=False)
    verify_asset(protocol['base_model']);domain=read(protocol['model_contract'])
    tree=ET.parse(protocol['base_model']['path']);model=tree.getroot().find('Model')
    for c in model.iter('Coordinate'):
        for k in ('default_value','range','locked','clamped'):
            v=domain['coordinates'][c.get('name')][k]
            c.find(k).text=' '.join(map(str,v)) if isinstance(v,list) else str(v).lower()
    path=dest/'M_K_template.osim';tree.write(path,encoding='utf-8',xml_declaration=True);modelref=asset(path)
    fk=TargetFK(modelref,domain);x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]]);R,P=fk.forward(x)
    segments={'Pelvis':dict(body='pelvis',local_frame=frame()),'Thorax':dict(body='torso',local_frame=frame()),'Head':dict(body='attachment:head',local_frame=frame())}
    for s,label in [('l','L'),('r','R')]:
        for name,body in [('UpperArm','humerus'),('Forearm','radius'),('Hand','hand'),('Thigh','femur'),('Shank','tibia'),('Foot','calcn')]:
            b=body+'_'+s;offset=np.zeros(3)
            if name=='Forearm':offset=R[b][0].T@(P['ulna_'+s][0]-P[b][0])
            if name=='Foot':offset=R[b][0].T@(P['talus_'+s][0]-P[b][0])
            segments[label+name]=dict(body=b,local_frame=frame(offset))
    segments={name:segments[name] for name in CANONICAL_BODIES}
    mapping=write_new(dest/'canonical_mapping.json',dict(schema='canonical-template-mapping-s7-v1',actor_id='generic_template',
        m_k_actor=modelref,segments=segments,canonical_bodies=list(CANONICAL_BODIES),local_frame_source='unmodified native target body axes; no actor data'))
    h=protocol['template_head']
    attachment=write_new(dest/'head_neck_attachment.json',dict(schema='head-neck-attachment-v1',actor_id='generic_template',version='s7-template',
        m_k_actor=modelref,fixed=True,estimated_per_motion=False,pose_operator='independent_SO3_head_relative_to_torso',
        parameters=dict(thorax_to_neck=frame(h['thorax_to_neck_m']),neck_to_head=frame(h['neck_to_head_m'])),provenance=h,**FLAGS))
    return write_new(dest/'freeze.json',dict(actor_id='generic_template',version='s7-template',variant='subtalar_locked',frozen=True,
        model=modelref,mapping=mapping,attachment=attachment,calibration_motions=[],immutable_assets=[modelref,mapping,attachment],**FLAGS))


def main():
    pref=asset(CFG/'s7_k2_fixed_actor_v1.json');cfg=read(pref);panel=read(asset(CFG/'s7_development_panel_v1.json'));out=Path(cfg['output_root'])
    generic=template(cfg,out);registry=read(cfg['registry']);rows=[]
    for actor in panel['actors']:
        actor_id=actor['actor_id'];entry=next(r for r in registry['actors'] if r['actor_id']==actor_id)
        evidence=read(entry['receipt']);receipt=read(actor['cache_receipt']);freeze=read(actor['freeze'])
        assert entry['partition']=='development' and entry['state']=='target_ready' and receipt['target_evidence']==entry['receipt']
        assert evidence['m_k_actor']==freeze['model'] and evidence['mapping']==freeze['mapping'] and evidence['head_neck_attachment']==freeze['attachment']
        # Static native A model/certificate hashes are checked OFFLINE only.
        for key in ('source_model','source_certificate'):verify_asset(actor[key])
        expected=dict(zip(CACHE_FIELDS,[actor['source_certificate']['sha256'],actor['source_model']['sha256'],freeze['model']['sha256'],
            freeze['attachment']['sha256'],freeze['mapping']['sha256'],cfg['contract']['sha256'],cfg['continuity_protocol']['sha256']]))
        assert receipt['cache_fields']==expected and receipt['cache_key']==cache_key(actor_id=actor_id,actor_version='v3.3',**expected)
        for arm,fref in [('B',generic),('C',actor['freeze'])]:
            f=read(fref);detached=copy.deepcopy(receipt)
            if arm=='B':
                detached['version']='s7-template';detached['cache_fields'].update(m_k_actor_sha256=f['model']['sha256'],
                    head_neck_attachment_sha256=f['attachment']['sha256'],mapping_sha256=f['mapping']['sha256'])
                detached['cache_key']=cache_key(actor_id=actor_id,actor_version=detached['version'],**detached['cache_fields'])
            cap=write_new(out/'capabilities'/f'{actor_id.replace("/","__")}_{arm}.json',dict(schema='k2-fixed-actor-capability-v1',
                actor_id=actor_id,partition='development',arm=arm,freeze=fref,model_contract=cfg['model_contract'],protocol=pref,
                frozen_cache_receipt=detached,source_receipt=actor['cache_receipt'],fixed_configuration_sha256=target_fingerprint(f['model']['path']),
                validation_windows=[w['window_id'] for w in panel['windows'] if w['actor_id']==actor_id],
                archival_evidence_expansion_permitted=False,models_updated=0,**FLAGS))
            rows.append(dict(actor_id=actor_id,arm=arm,capability=cap))
    write_new(out/'capabilities.json',dict(protocol=pref,entries=rows,template=generic))
    print('Published 32 actor/arm capabilities; zero motion payloads read')


if __name__=='__main__':main()
