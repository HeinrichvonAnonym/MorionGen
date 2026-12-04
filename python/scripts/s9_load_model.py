"""Single-hop GC Rajagopal geometry/inertia; muscle physiology stays byte-exact."""
import copy,xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path
from motiogen.evalkit.alignment.s9_load_access import ROOT,OUT,DISK,read,write,asset,verify
from motiogen.evalkit.alignment.core.target_kinematics import TargetFK
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES,verify_model
from motiogen.evalkit.alignment.core.actor_projection import frame

ANTHRO={'1':(64.6,1.66,'r'),'3':(78.4,1.67,'l'),'4':(66.7,1.68,'r'),'5':(75.,1.80,'l'),'6':(70.,1.72,'r')}
PHYSIO=('max_isometric_force','optimal_fiber_length','tendon_slack_length','pennation_angle_at_optimal','max_contraction_velocity')


def muscle_parameters(root):
 return {n.get('name'):{k:n.findtext(k) for k in PHYSIO} for n in root.iter() if n.tag.endswith('Muscle')}


def main():
 import opensim as osim
 osim.Logger.removeFileSink()
 old=read(DISK/'outputs/20261129_s8_prep_han_kxdev_and_k2_stress/registration.json');source=old['base_model'];verify(source)
 domain_ref=asset(ROOT/'config/evalkit_actor_prior_v1/contracts/rajagopal_base.json');assert domain_ref['sha256']==old['model_contract']['sha256'];domain=read(domain_ref)
 tree=ET.parse(source['path']);base=tree.getroot();phys=muscle_parameters(base)
 # Register native domain before any actor derivation, without changing axes/functions.
 for coordinate in base.iter('Coordinate'):
  spec=domain['coordinates'][coordinate.get('name')]
  for k in ('default_value','range','locked','clamped'):
   node=coordinate.find(k)
   if node is None:node=ET.SubElement(coordinate,k)
   v=spec[k];node.text=' '.join(map(str,v)) if isinstance(v,list) else str(v).lower()
 dest=OUT/'models_gauge_v2';dest.mkdir(parents=True,exist_ok=True);p=dest/'registered_base.osim';tree.write(p,encoding='utf-8',xml_declaration=True)
 base_ref=asset(p);fk=TargetFK(base_ref,domain);x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]]);br,bp=fk.forward(x)
 total=sum(float(b.findtext('mass')) for b in base.iter('Body'));entries=[]
 for c in ('1','3','4','5','6'):
  folder=dest/c;folder.mkdir(exist_ok=True);calref=asset(DISK/'outputs/20261128_grand_challenge_lowerlimb_cert_v1'/('collection_'+c+'_layout_1')/'calibration.json');cal=read(calref);geo=cal['geometry'];offsets=dict(zip(geo['names'],np.asarray(geo['offsets_m'])));mass,height,side=ANTHRO[c]
  root=copy.deepcopy(base);model=root.find('Model');model.set('name','GC_'+c+'_X5');model.find('gravity').text='0 -9.80665 0';scales={b.get('name'):1. for b in model.iter('Body')}
  for s,l in [('l','L'),('r','R')]:
   scales['femur_'+s]=float(np.linalg.norm(offsets[l+'Shank'])/np.linalg.norm(bp['tibia_'+s][0]-bp['femur_'+s][0]))
   scales['tibia_'+s]=float(np.linalg.norm(offsets[l+'Foot'])/np.linalg.norm(bp['talus_'+s][0]-bp['tibia_'+s][0]))
  for j in model.find('JointSet/objects'):
   for f in j.findall('frames/PhysicalOffsetFrame'):
    body=f.findtext('socket_parent').split('/')[-1];v=np.fromstring(f.findtext('translation'),sep=' ')*scales.get(body,1.);f.find('translation').text=' '.join(map(str,v))
   if j.get('name') in ('hip_l','hip_r'):
    f=next(f for f in j.findall('frames/PhysicalOffsetFrame') if f.get('name')==j.findtext('socket_parent_frame'));v=offsets[('L' if j.get('name').endswith('l') else 'R')+'Thigh'];f.find('translation').text=' '.join(map(str,v))
  ledger=[];alpha=mass/total
  for b in model.iter('Body'):
   s=scales[b.get('name')];before={k:b.findtext(k) for k in ('mass','mass_center','inertia')}
   b.find('mass').text=str(float(before['mass'])*alpha);b.find('mass_center').text=' '.join(map(str,np.fromstring(before['mass_center'],sep=' ')*s));b.find('inertia').text=' '.join(map(str,np.fromstring(before['inertia'],sep=' ')*alpha*s*s))
   ledger.append(dict(body=b.get('name'),scale=s,alpha=alpha,before=before,after={k:b.findtext(k) for k in before}))
  # Existing K2 geometric convention changes joint frame translations only.
  # Muscle paths/strength/length parameters are inherited, never force-fitted.
  assert muscle_parameters(root)==phys
  path=folder/'model.osim';ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True);ref=asset(path)
  issues=verify_model(path,domain)
  if issues:raise ValueError(issues)
  fk1=TargetFK(ref,domain);rr,pp=fk1.forward(x)
  segments={'Pelvis':dict(body='pelvis',local_frame=frame()),'Thorax':dict(body='torso',local_frame=frame()),'Head':dict(body='attachment:head',local_frame=frame())}
  for s,l in [('l','L'),('r','R')]:
   for name,body in [('UpperArm','humerus'),('Forearm','radius'),('Hand','hand'),('Thigh','femur'),('Shank','tibia'),('Foot','calcn')]:
    b=body+'_'+s;v=np.zeros(3)
    if name=='Forearm':v=rr[b][0].T@(pp['ulna_'+s][0]-pp[b][0])
    if name=='Foot':v=rr[b][0].T@(pp['talus_'+s][0]-pp[b][0])
    segments[l+name]=dict(body=b,local_frame=frame(v))
  mapping=write(folder/'mapping.json',dict(segments={k:segments[k] for k in CANONICAL_BODIES}))
  attachment=write(folder/'attachment.json',dict(parameters=dict(thorax_to_neck=frame((0,.45,0)),neck_to_head=frame((0,.15,0))),fixed=True,estimated_per_motion=False,head_observation=False,new_body_mass_added=False))
  freeze=write(folder/'freeze.json',dict(model=ref,mapping=mapping,attachment=attachment))
  # Source surface gauges are NOT native bone axes. Match each frozen
  # proximal-distal joint line by the unique minimum rotation, no force fit.
  from scipy.spatial.transform import Rotation
  rotations={k:np.eye(3) for k in geo['names']}
  for side,prefix in [('l','L'),('r','R')]:
   for body,child,nativebody,nativechild in [('Thigh','Shank','femur','tibia'),('Shank','Foot','tibia','talus')]:
    b=nativebody+'_'+side;ch=nativechild+'_'+side
    source_line=offsets[prefix+child];native_line=rr[b][0].T@(pp[ch][0]-pp[b][0]);u=source_line/np.linalg.norm(source_line);v=native_line/np.linalg.norm(native_line)
    axis=np.cross(u,v);sine=np.linalg.norm(axis);angle=np.arctan2(sine,np.dot(u,v))
    rotations[prefix+body]=np.eye(3) if sine<1e-12 else Rotation.from_rotvec(axis/sine*angle).as_matrix()
    assert np.linalg.norm(rotations[prefix+body]@u-v)<1e-12
  native=osim.Model(str(path));state=native.initSystem();mk=native.updMarkerSet();mk.clearAndDestroy()
  for name,owner in zip(cal['local_sites_m'],cal['owners']):
   bodyname=geo['names'][owner];spec=segments[bodyname];local=rotations[bodyname]@np.asarray(cal['local_sites_m'][name])+np.asarray(spec['local_frame'])[:3,3]
   marker=osim.Marker('GC_'+name,native.updBodySet().get(spec['body']),osim.Vec3(*map(float,local)));native.addMarker(marker)
  native.finalizeConnections();ikmodel=folder/'marker_model.osim';native.printToXML(str(ikmodel))
  # Native serialization can change decimal formatting, compare values not strings.
  actual=muscle_parameters(ET.parse(ikmodel).getroot());assert all(float(actual[n][k])==float(phys[n][k]) for n in phys for k in PHYSIO if phys[n][k] is not None)
  proof=write(folder/'provenance.json',dict(source=source,source_geometry=calref,model_contract=domain_ref,mass_kg=mass,height_m=height,implant_side=side,body_ledger=ledger,total_mass_error_kg=abs(sum(float(b.findtext('mass')) for b in model.iter('Body'))-mass),muscle_parameters_unchanged=True,muscle_paths_inherited_not_anatomically_qualified=True,source_joint_axes_are_surface_gauges_not_bone_truth=True,upper_body='unobserved; neutral model convention; no new head mass',geometry_updates_from_force=0,surface_to_native_minimum_rotations={k:v.tolist() for k,v in rotations.items()},anthropometry_source='publisher Competition Data Description' if c!='6' else 'https://pmc.ncbi.nlm.nih.gov/articles/PMC6056185/',limitation='inherited muscle paths/lengths and coupled knee geometry; no force-fit or extra scaling of physiological parameters'))
  entries.append(dict(competition=c,mass=mass,height=height,side=side,freeze=freeze,model=asset(ikmodel),model_contract=domain_ref,provenance=proof))
 write(dest/'registry.json',entries);print('derived',len(entries),'models; muscle physiology unchanged')
if __name__=='__main__':main()
