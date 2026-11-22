"""Explicit OpenSim bridge. Never fits motion or inertial parameters."""
from pathlib import Path

import numpy as np

from .common import save_json, sha256
from .wrench import clock


def export_loads(series, directory):
    import opensim as osim
    series.validate(); directory = Path(directory).resolve(); directory.mkdir(parents=True, exist_ok=True)
    if not (series.force_valid.all() and series.moment_valid.all()):
        raise ValueError('ID requires complete external wrenches in its declared time window; missing is not zero')
    labels = []; blocks = []
    loads = osim.ExternalLoads()
    for c, desc in enumerate(series.contacts):
        if desc['kind'] == 'unassigned_plate':
            raise ValueError('Assign measured wrench to an actual body before exporting ID loads')
        prefix = f'x{c}_'
        labels += [prefix+n+a for n in ('force_', 'point_', 'moment_') for a in 'xyz']
        blocks += [series.force[:, c], series.reference[:, c], series.moment[:, c]]
        force = osim.ExternalForce(); force.setName(desc['id']); force.set_applied_to_body(desc['body'])
        force.set_force_expressed_in_body('ground'); force.set_point_expressed_in_body('ground')
        force.set_force_identifier(prefix+'force_'); force.set_point_identifier(prefix+'point_'); force.set_torque_identifier(prefix+'moment_')
        loads.cloneAndAppend(force)
    table = osim.TimeSeriesTable(); table.setColumnLabels(labels)
    for t, row in zip(series.times, np.concatenate(blocks, axis=1)):
        table.appendRow(float(t), osim.RowVector(row.tolist()))
    path = directory/'external_loads.mot'; xml = directory/'ExternalLoads.xml'
    osim.STOFileAdapter.write(table, str(path)); loads.setDataFileName(str(path)); loads.printToXML(str(xml))
    # Point is the explicit wrench reference, not necessarily a COP (e.g. grasp, flight).
    save_json(directory/'external_loads.receipt.json', dict(convention='world force, point and moment at point; SI',
              contacts=series.contacts, mot_sha256=sha256(path), xml_sha256=sha256(xml)))
    return path, xml


def inverse_dynamics(model_path, coordinates, loads_xml, directory, interval):
    """Net generalized force: remove original actuators, contacts and passive forces.

    Gravity remains the model gravity; external loads are added exactly once by ID.
    The original source model is never overwritten.
    """
    import opensim as osim
    from motiogen.biomech import read_storage
    directory = Path(directory).resolve(); directory.mkdir(parents=True, exist_ok=True)
    model = osim.Model(str(Path(model_path).resolve()))
    force_set = model.updForceSet()
    removed = [dict(name=force_set.get(i).getName(), type=force_set.get(i).getConcreteClassName()) for i in range(force_set.getSize())]
    force_set.clearAndDestroy(); model.finalizeConnections(); model.initSystem()
    net = directory/'net_id_model.osim'; model.printToXML(str(net))
    tool = osim.InverseDynamicsTool(); tool.setModel(model)
    tool.setCoordinatesFileName(str(Path(coordinates).resolve())); tool.setLowpassCutoffFrequency(-1)
    tool.setStartTime(float(interval[0])); tool.setEndTime(float(interval[1])); tool.setResultsDir(str(directory))
    tool.setOutputGenForceFileName('net_joint_moments.sto')
    if loads_xml is not None:
        tool.setExternalLoadsFileName(str(Path(loads_xml).resolve()))
    tool.printToXML(str(directory/'setup_id.xml'))
    if not tool.run(): raise RuntimeError('OpenSim ID tool reported failure')
    save_json(directory/'id.receipt.json', dict(model_sha256=sha256(model_path), coordinate_sha256=sha256(coordinates),
              loads_sha256=sha256(loads_xml) if loads_xml else None, removed_original_forces=removed,
              gravity_retained=True, lowpass_cutoff=-1, interval=list(interval), convention='net joint generalized forces'))
    return read_storage(directory/'net_joint_moments.sto')


def reference_kinematics(model_path, coordinates):
    import opensim as osim
    from motiogen.biomech import read_storage
    from motiogen.evalkit.k.constraints import couplers, synchronize
    times, labels, values = read_storage(coordinates); clock(times)
    table = osim.TimeSeriesTable(str(coordinates))
    degrees = table.hasTableMetaDataKey('inDegrees') and table.getTableMetaDataAsString('inDegrees').lower() == 'yes'
    model = osim.Model(str(model_path)); state = model.initSystem(); coords = model.getCoordinateSet()
    bindings = couplers(model, state)
    mapped = {label.split('/')[-2] if label.endswith('/value') else label for label in labels}
    dependent = {binding[0].getName() for binding in bindings}
    for i in range(coords.getSize()):
        coordinate = coords.get(i)
        if coordinate.getName() not in mapped | dependent and not coordinate.getLocked(state):
            raise ValueError('Unspecified independent reference coordinate: '+coordinate.getName())
    bodies = model.getBodySet(); names = [bodies.get(i).getName() for i in range(bodies.getSize())]
    c = np.empty((len(times), len(names), 3)); r = np.empty((len(times), len(names), 3, 3))
    origins = np.empty_like(c)
    joints = model.getJointSet()
    body_index = {name:i for i,name in enumerate(names)}
    body_parents = np.full(len(names), -2, dtype=int)
    joint_names = ['']*len(names); joint_types = ['']*len(names); child_frames = [None]*len(names)
    for ji in range(joints.getSize()):
        joint = joints.get(ji)
        parent = joint.getParentFrame().findBaseFrame().getName()
        child = joint.getChildFrame().findBaseFrame().getName()
        if child not in body_index or (parent != 'ground' and parent not in body_index):
            raise ValueError('Joint sockets do not form a declared body tree')
        b = body_index[child]
        if body_parents[b] != -2: raise ValueError('Multiple parent joints: closed model graph unsupported')
        body_parents[b] = -1 if parent == 'ground' else body_index[parent]
        joint_names[b] = joint.getName(); joint_types[b] = joint.getConcreteClassName(); child_frames[b] = joint.getChildFrame()
    if np.any(body_parents == -2): raise ValueError('Body without a declared parent joint')
    from .joint_moments import descendants
    descendants(body_parents)
    joint_child_points = np.empty_like(c)
    joint_child_axes_z = np.empty_like(c)
    resolved = np.empty((len(times), coords.getSize()))
    for t, row in enumerate(values):
        state.setTime(float(times[t]))
        for k, label in enumerate(labels):
            name = label.split('/')[-2] if label.endswith('/value') else label
            if not coords.contains(name): raise ValueError('Unmapped motion coordinate: '+label)
            coordinate = coords.get(name)
            coordinate.setValue(state, float(np.deg2rad(row[k]) if degrees and coordinate.getMotionType() == 1 else row[k]), False)
        synchronize(state, bindings); model.realizePosition(state)
        resolved[t] = [coords.get(i).getValue(state) for i in range(coords.getSize())]
        for b, name in enumerate(names):
            body = bodies.get(name); transform = body.getTransformInGround(state)
            center = body.findStationLocationInGround(state, body.getMassCenter())
            c[t, b] = [center[i] for i in range(3)]
            origins[t, b] = [transform.p()[i] for i in range(3)]
            r[t, b] = [[transform.R().get(i, j) for j in range(3)] for i in range(3)]
            jp = child_frames[b].getPositionInGround(state)
            joint_child_points[t,b] = [jp[i] for i in range(3)]
            jr = child_frames[b].getTransformInGround(state).R()
            joint_child_axes_z[t,b] = [jr.get(i,2) for i in range(3)]
    masses = np.array([bodies.get(name).getMass() for name in names]); inertia = []
    for name in names:
        value = bodies.get(name).getInertia()
        diagonal = value.getMoments(); products = value.getProducts()
        inertia.append([[diagonal[0], products[0], products[1]],
                        [products[0], diagonal[1], products[2]],
                        [products[1], products[2], diagonal[2]]])
    gravity = np.array([model.getGravity()[i] for i in range(3)])
    return dict(times=times, centers=c, rotations=r, masses=masses, inertias_body=np.array(inertia),
                gravity=gravity, origins=origins, body_names=np.array(names),
                body_parents=body_parents, joint_names=np.array(joint_names), joint_types=np.array(joint_types),
                joint_child_points=joint_child_points,
                joint_child_axes_z=joint_child_axes_z,
                coordinate_names=np.array([coords.get(i).getName() for i in range(coords.getSize())]),
                resolved_coordinates_rad_m=resolved)
