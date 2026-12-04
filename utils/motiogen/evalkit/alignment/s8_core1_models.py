"""One-hop inertial derivation; parent geometry and trajectories are immutable."""
import copy
import xml.etree.ElementTree as ET
import numpy as np
from .s8_core1_access import OUT, PRIOR, ROOT, FLAGS, read, write, asset, verify, require_actor
from .core.target_kinematics import TargetFK, NativeTarget


def tensor(v):
    xx, yy, zz, xy, xz, yz = v
    return np.array([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])


def geometry_xml(tree):
    t = copy.deepcopy(tree)
    for body in t.findall('.//BodySet/objects/Body'):
        for key in ('mass', 'mass_center', 'inertia'):
            body.remove(body.find(key))
    gravity = t.find('.//Model/gravity')
    if gravity is not None: gravity.text = 'ignored_gravity_magnitude'
    return ET.tostring(t.getroot())


def derive_xml(parent, mass, scales):
    tree = ET.parse(parent); before = geometry_xml(tree)
    bodies = tree.findall('.//BodySet/objects/Body')
    total = sum(float(b.findtext('mass')) for b in bodies); alpha = mass/total
    rows = []
    for b in bodies:
        name = b.get('name'); scale = scales.get(name,1.)
        m = float(b.findtext('mass')); c = np.fromstring(b.findtext('mass_center'),sep=' ')
        I = np.fromstring(b.findtext('inertia'),sep=' ')
        new_m, new_c, new_I = alpha*m, scale*c, alpha*scale**2*I
        eigen = np.linalg.eigvalsh(tensor(new_I))
        if new_m <= 0 or eigen.min() <= 0 or eigen.max() > eigen.sum()-eigen.max()+1e-12:
            raise ValueError('invalid_inertia: '+name)
        b.find('mass').text = repr(new_m)
        b.find('mass_center').text = ' '.join(map(repr,new_c.tolist()))
        b.find('inertia').text = ' '.join(map(repr,new_I.tolist()))
        rows.append(dict(body=name,scale=scale,mass_before_kg=m,mass_after_kg=new_m,
            COM_before_m=c.tolist(),COM_after_m=new_c.tolist(),inertia_before_kgm2=I.tolist(),
            inertia_after_kgm2=new_I.tolist(),principal_inertias_kgm2=eigen.tolist(),
            source='frozen parent BSIP; registered geometry scale' if name in scales else 'frozen parent BSIP; no independently registered scale, s=1'))
    tree.find('.//Model/gravity').text = '0 -9.80665 0'
    if geometry_xml(tree) != before: raise ValueError('kinematic_model_changed')
    if abs(sum(r['mass_after_kg'] for r in rows)-mass) >= 1e-6: raise ValueError('mass_conservation')
    return tree, rows, total


def derive_actor(actor, registration):
    sid = require_actor(actor['actor_id']); verify(actor['model'])
    scales = {p['parameter'].split('/')[1]:p['value'] for p in read(actor['geometry_provenance'])['parameters'] if p['parameter'].startswith('scale/')}
    for side in ('l','r'): scales['ulna_'+side] = scales['radius_'+side]
    tree, rows, total = derive_xml(actor['model']['path'], actor['mass_kg'], scales)
    dest = OUT/('han__'+sid)/'model'; dest.mkdir(parents=True,exist_ok=True)
    path = dest/'M_X.osim'
    if path.exists():
        if ET.tostring(ET.parse(path).getroot()) != ET.tostring(tree.getroot()):
            raise ValueError('existing_model_changed')
    else:
        tree.write(path, encoding='utf-8', xml_declaration=True)
    ref = asset(path)
    source_cfg = read(ROOT/'config/evalkit_osim_alignment_v1/s8_prep_han_protocol_v1.json')
    domain = read(source_cfg['model_contract']); fk = TargetFK(actor['model'],domain)
    neutral = fk.defaults.copy(); states = [neutral]
    for n in fk.free:
        for bound in domain['coordinates'][n]['range']:
            q = neutral.copy(); q[fk.index[n]]=bound
            states.append(fk.full_coordinates(q[[fk.index[k] for k in fk.free]][None])[0])
    references=[]
    for row in registration['records']:
        if row['actor_id'] != actor['actor_id'] or not row['states']: continue
        verify(row['states'])
        with np.load(row['states']['path'],allow_pickle=False) as z:
            q=z['q']; ids=np.unique([0,len(q)//2,len(q)-1]); states.extend(q[ids]); references.append(dict(motion_id=row['motion_id'],indices=ids.tolist()))
    q=np.asarray(states)
    import opensim as o
    o.Logger.removeFileSink()
    before=NativeTarget(actor['model'],fk.names); after=NativeTarget(ref,fk.names)
    bodies=list(before.bodies)
    A=before.evaluate(q,bodies); B=after.evaluate(q,bodies)
    error=float(np.max(abs(A[...,:3,3]-B[...,:3,3]))); rotation=float(np.max(abs(A[...,:3,:3]-B[...,:3,:3])))
    if error >= 1e-12 or rotation >= 1e-12: raise ValueError('native_FK_changed')
    verify(actor['model'])
    receipt=dict(schema='s8-core1-MX-receipt-v1',actor_id=actor['actor_id'],parent=actor['model'],model=ref,
        geometry_provenance=actor['geometry_provenance'],source_mass_kg=total,target_mass_kg=actor['mass_kg'],height_m=actor['height_m'],
        derived_mass_kg=sum(r['mass_after_kg'] for r in rows),bodies=rows,alpha=actor['mass_kg']/total,
        coordinate_names=fk.names,all_body_names=bodies,native_FK_max_m=error,native_rotation_matrix_max=rotation,
        native_FK_poses=len(q),native_FK_bodies=len(bodies),trajectory_samples=references,geometry_identical=True,
        knee_max_deg=140,subtalar_locked=True,head_mass_policy='unchanged lumped parent torso; pose attachment has no new mass',**FLAGS)
    return write(dest/'receipt.json',receipt)


def mesh_vertices(model_path):
    from scipy.spatial import ConvexHull
    root=ET.parse(model_path); result={}; geometry=ROOT.parent/'.local/share/opensimcreator/resources/OpenSimCreator/geometry'
    for side in ('l','r'):
        for part in ('calcn','toes'):
            name=part+'_'+side; vertices=[]
            for m in root.findall('.//Body[@name="'+name+'"]//Mesh'):
                if m.findtext('socket_frame')!='..': raise ValueError('unsupported_mesh_frame')
                path=geometry/m.findtext('mesh_file'); a=ET.parse(path).find('.//Points/DataArray')
                if a.get('format')!='ascii': raise ValueError('unsupported_mesh_format')
                vertices.append(np.fromstring(a.text,sep=' ').reshape(-1,3)*np.fromstring(m.findtext('scale_factors'),sep=' '))
            v=np.concatenate(vertices);result[name]=v[ConvexHull(v).vertices]
    return result
