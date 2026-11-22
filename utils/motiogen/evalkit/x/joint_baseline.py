"""R + supplied measured-allocation diagnostic for physical 3D joint moments."""
import json
from pathlib import Path
import time

import numpy as np

from .common import identity,save_json,sha256
from .joint_moments import build
from .opensim_io import reference_kinematics
from .solver import Contact
from motiogen.biomech import read_storage
from .wrench import WrenchSeries


def run(source,baseline,output):
    source,baseline,output=map(Path,(source,baseline,output))
    if output.exists():raise FileExistsError('Use a new physical-joint diagnostic version')
    output.mkdir(parents=True);started=time.monotonic()
    k=reference_kinematics(source/'source_kinematic_model.osim',source/'source_kinematics.mot')
    reference=output/'reference_with_joint_tree.npz';np.savez_compressed(reference,**k)
    w=WrenchSeries.load(source/'upstream_body_loads.npz')
    contacts=[Contact(d,np.ones(len(w.times),bool),w.reference[:,i],np.tile(np.eye(3),(len(w.times),1,1))) for i,d in enumerate(w.contacts)]
    # Values of one here are algebraic SI map scales, not subject BW/stature.
    # Evaluation returns physical Nm regardless; no prediction/scoring is done.
    mapping=build(k,contacts,1.,1.,dict(role='diagnostic R + upstream allocation; not per-contact GT',
        scale_convention='unit SI scales only, not anthropometric normalization',reference_sha256=sha256(reference),
        measured_load_sha256=sha256(source/'upstream_body_loads.npz')))
    mapping.save(output/'physical_joint_map.npz');moments=mapping.evaluate(w)
    np.savez_compressed(output/'net_joint_moments.npz',times=k['times'],moments_Nm=moments,joint_names=np.array(mapping.joint_names))
    itimes,labels,values=read_storage(baseline/'id/net_joint_moments.sto')
    if len(itimes)!=len(k['times']) or not np.allclose(itimes,k['times'],rtol=0,atol=1e-7):
        raise ValueError('ID/reference clock mismatch; no offset or bandwidth search allowed')
    # Only simple PinJoints have a direct scalar axis projection here. Custom
    # joints can have translation coupling; never call their generalized torque
    # the Cartesian moment vector or force a numerical equivalence.
    scalar=[];model_json=json.loads((baseline/'baseline.json').read_text())
    import opensim as osim
    model=osim.Model(str(source/'source_kinematic_model.osim'));joints=model.getJointSet()
    for j,name in enumerate(mapping.joint_names):
        joint=joints.get(name)
        if joint.getConcreteClassName()!='PinJoint':continue
        label=joint.get_coordinates(0).getName()+'_moment'
        if label not in labels:continue
        body_index=k['joint_names'].tolist().index(name)
        projection=np.sum(moments[:,j]*k['joint_child_axes_z'][:,body_index],axis=1)
        difference=projection-values[:,labels.index(label)];interior=difference[2:-2]
        scalar.append(dict(joint=name,coordinate_label=label,full_window_rmse_Nm=float(np.sqrt(np.mean(difference**2))),
            interior_rmse_Nm=float(np.sqrt(np.mean(interior**2))),interior_max_abs_Nm=float(np.max(np.abs(interior)))))
    result=dict(status='diagnostic_not_qualified',formal_acceptance=False,definition=mapping.metadata,
        source=str(source),baseline=str(baseline),source_model_sha256=sha256(source/'source_kinematic_model.osim'),
        source_motion_sha256=sha256(source/'source_kinematics.mot'),source_baseline_sha256=sha256(baseline/'baseline.json'),
        source_layer='upstream allocation, not independently certified per-body GT',frames=len(k['times']),
        included_joint_count=len(mapping.joint_names),joint_names=mapping.joint_names,
        finite=bool(np.isfinite(moments).all()),pin_axis_id_comparison=scalar,
        comparison='shared physical reference, finite differences versus OpenSim spline derivatives; diagnostic only, no cutoff/mass/offset adjustment',
        baseline_status=model_json['status'],identity=identity(),elapsed_s=time.monotonic()-started)
    save_json(output/'joint_baseline.json',result);return result
