"""Compose existing native joint subtrees without inventing new joint freedom."""
from pathlib import Path
from copy import deepcopy
import xml.etree.ElementTree as ET
import sys
import os
from .artifacts import asset,write_new,verify_asset
from ..rom.gold import kinematic_copy


def build(upper_path,lower_path,output):
    import opensim as osim
    osim.Logger.setLevelString('error');output=Path(output);output.mkdir(parents=True,exist_ok=False)
    sources=[asset(__file__),asset(Path(__file__).resolve().parents[1]/'rom/gold.py'),asset(upper_path),asset(lower_path)]
    registration=write_new(output/'registration.json',{'identity':sources,'python':sys.version,
        'executable':str(Path(sys.executable).resolve()),'opensim':osim.GetVersion(),
        'threads':{k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
        'motion_observations_used':False,'anatomical_truth_claim':False})
    upper=osim.Model(str(kinematic_copy(upper_path,output/'sources'/'upper')))
    lower=osim.Model(str(kinematic_copy(lower_path,output/'sources'/'lower')))
    # Retain the upper prior's pelvis/hip attachment locations. Lower joint
    # laws and their child frames are copied verbatim; no motion-derived seam.
    us=upper.initSystem();ls=lower.initSystem();connections=[]
    for side in ('l','r'):
        a=upper.getJointSet().get('hip_'+side).getParentFrame().findTransformInBaseFrame()
        b=lower.getJointSet().get('hip_'+side).getParentFrame().findTransformInBaseFrame()
        gap=max(abs(a.p().get(i)-b.p().get(i)) for i in range(3))
        rotation=max(abs(a.R().get(i,j)-b.R().get(i,j)) for i in range(3) for j in range(3))
        if rotation>1e-8:raise ValueError('Native pelvis axes differ; explicit coordinate transport is required')
        parent=osim.PhysicalOffsetFrame.safeDownCast(lower.updJointSet().get('hip_'+side).getParentFrame())
        parent.set_translation(a.p())
        connections.append({'hip':'hip_'+side,'original_parent_origin_gap_m':gap,'parent_rotation_matrix_gap':rotation,
            'fixed_parent_location_m':[a.p().get(i) for i in range(3)],'policy':'retain MASI pelvis attachment; independent of all motion observations'})
    bodies=[name+'_'+s for s in ('l','r') for name in ('femur','tibia','talus','calcn','toes')]
    joints=[name+'_'+s for s in ('l','r') for name in ('hip','knee','ankle','subtalar','mtp')]
    # Mutating a connected OpenSim BodySet can leave native frame references
    # dangling. Compose the serialized component tree, then build a fresh model.
    up=output/'upper_native.osim';low=output/'lower_native.osim'
    upper.printToXML(str(up));lower.printToXML(str(low))
    tree=ET.parse(up);target_model=tree.getroot().find('Model');source_model=ET.parse(low).getroot().find('Model')
    copied_bodies=bodies+['patella_l','patella_r']
    copied_joints=[name+'_'+s for s in ('l','r') for name in ('hip','walker_knee','patellofemoral','ankle','subtalar','mtp')]
    for tag,removed,copied in [('BodySet',bodies,copied_bodies),('JointSet',joints,copied_joints)]:
        destination=target_model.find(tag+'/objects');source=source_model.find(tag+'/objects')
        for item in list(destination):
            if item.get('name') in removed:destination.remove(item)
        available={item.get('name'):item for item in source}
        for name in copied:destination.append(deepcopy(available[name]))
    destination=target_model.find('ConstraintSet/objects');constraint_names=[]
    for item in source_model.find('ConstraintSet/objects'):
        destination.append(deepcopy(item));constraint_names.append(item.get('name'))
    target_model.set('name','MASI_upper_Rajagopal2023_lower_optical_prior')
    target=output/'prior.osim';tree.write(target,encoding='utf-8',xml_declaration=True)
    checked=osim.Model(str(target));checked.initSystem()
    for ref in sources:verify_asset(ref)
    return write_new(output/'composition.json',{'schema':'declared-optical-articulated-prior-composition-v1',
        'registration':registration,
        'model':asset(target),'upper_source':asset(upper_path),'lower_source':asset(lower_path),
        'copied_bodies':copied_bodies,'copied_joints':copied_joints,'copied_constraints':constraint_names,
        'pelvis_connections':connections,'new_independent_coordinates_added':False,
        'scope':'Native MASI shoulder/cervical/trunk chain, native Rajagopal 2023 lower limbs and patellar couplers. Source MASI marker sites are initialization priors only, jointly recalibrated from optical data.',
        'ROM_limits_changed':False,'A_qualified':False,'anatomical_truth_claim':False})
