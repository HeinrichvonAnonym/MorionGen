"""Native-model measurements and actual VTP mesh/muscle-path rendering."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull

from ..artifacts import write_new, asset
from ..core._io import read
from ..core.target_kinematics import NativeTarget, TargetFK
from ..core.handoff_contract import verify_model
from .calibration import GEOMETRY, osim


def vec(v):return np.array([v.get(i) for i in range(3)])


def meshes(path):
    root=ET.parse(path);result=[]
    for body in root.findall('.//BodySet/objects/Body'):
        direct=body.findall('attached_geometry/Mesh')
        if len(direct)!=len(body.findall('.//Mesh')):raise ValueError('unhandled_nested_mesh_frame')
        for mesh in direct:
            if mesh.findtext('socket_frame')!='..':raise ValueError('unhandled_mesh_socket')
            ref=Path(GEOMETRY)/mesh.findtext('mesh_file');xml=ET.parse(ref)
            points=xml.find('.//Points/DataArray')
            if points.get('format')!='ascii':raise ValueError('non_ascii_vtp')
            vertices=np.fromstring(points.text,sep=' ').reshape(-1,3)
            vertices*=np.fromstring(mesh.findtext('scale_factors'),sep=' ')
            arrays={a.get('Name'):np.fromstring(a.text,sep=' ',dtype=int) for a in xml.findall('.//Polys/DataArray')}
            faces=[];start=0
            for end in arrays['offsets']:
                polygon=arrays['connectivity'][start:end];start=end
                for j in range(1,len(polygon)-1):faces.append([polygon[0],polygon[j],polygon[j+1]])
            result.append(dict(body=body.get('name'),mesh=mesh.findtext('mesh_file'),vertices=vertices,faces=np.asarray(faces)))
    return result


def transform_meshes(native,geometry,q):
    bodies=list(native.bodies);T=native.evaluate(np.asarray(q)[None],bodies)[0]
    lookup=dict(zip(bodies,T));clouds=[]
    for g in geometry:
        tr=lookup[g['body']];clouds.append(g['vertices']@tr[:3,:3].T+tr[:3,3])
    return clouds,lookup


def neutral_coordinates(model_ref,domain):
    fk=TargetFK(model_ref,domain)
    x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    return fk,fk.full_coordinates(x)[0]


def inspect_model(model_ref,domain):
    fk,q=neutral_coordinates(model_ref,domain);native=NativeTarget(model_ref,fk.names)
    geometry=meshes(model_ref['path']);clouds,T=transform_meshes(native,geometry,q)
    pelvis=T['pelvis'];com=vec(native.model.calcMassCenterPosition(native.state))
    torso=T['torso'][:3,:3]@vec(native.bodies['torso'].getMassCenter())+T['torso'][:3,3]
    shoulder=float(np.mean([T[b][1,3] for b in ('humerus_l','humerus_r')]))
    skull=np.concatenate([v for g,v in zip(geometry,clouds) if 'skull' in g['mesh']])
    feet=np.concatenate([v for g,v in zip(geometry,clouds) if g['body'].startswith(('calcn','toes'))])
    height=float(skull[:,1].max()-feet[:,1].min())
    root=ET.parse(model_ref['path']);joint=root.find('.//JointSet/objects/*[@name="back"]')
    parent=next(f for f in joint.findall('frames/PhysicalOffsetFrame') if f.get('name')==joint.findtext('socket_parent_frame'))
    rows=[]
    for b in root.findall('.//BodySet/objects/Body'):
        I=np.fromstring(b.findtext('inertia'),sep=' ')
        matrix=np.array([[I[0],I[3],I[4]],[I[3],I[1],I[5]],[I[4],I[5],I[2]]]);eig=np.linalg.eigvalsh(matrix)
        rows.append(dict(body=b.get('name'),mass_kg=float(b.findtext('mass')),COM_local_m=np.fromstring(b.findtext('mass_center'),sep=' ').tolist(),
            inertia=I.tolist(),eigenvalues=eig.tolist(),inertia_valid=bool(eig.min()>0 and eig.max()<=eig.sum()-eig.max()+1e-12)))
    xy=feet[:,[0,2]];hull=ConvexHull(xy);inside=bool(np.max(hull.equations[:,:2]@com[[0,2]]+hull.equations[:,2])<=0)
    return dict(model=model_ref,back_parent_m=np.fromstring(parent.findtext('translation'),sep=' ').tolist(),
        shoulder_height_m=shoulder,torso_COM_height_m=float(torso[1]),torso_COM_minus_shoulder_m=float(torso[1]-shoulder),
        whole_COM_pelvis_m=(pelvis[:3,:3].T@(com-pelvis[:3,3])).tolist(),mesh_height_m=height,
        crown_y_m=float(skull[:,1].max()),sole_y_m=float(feet[:,1].min()),total_mass_kg=sum(r['mass_kg'] for r in rows),
        bodies=rows,mesh_count=len(geometry),both_feet_support_COM_inside=inside,
        support_claim='neutral bilateral projected mesh hull proxy; not contact truth',contract_issues=verify_model(model_ref['path'],domain))


def scaling_audit(base_ref,model_ref,scales):
    a,b=[ET.parse(r['path']) for r in (base_ref,model_ref)];rows=[]
    old={x.get('name'):x for x in a.findall('.//BodySet/objects/Body')}
    for body in b.findall('.//BodySet/objects/Body'):
        name=body.get('name');s=np.asarray(scales[name]);before=old[name]
        com_error=float(np.max(np.abs(np.fromstring(body.findtext('mass_center'),sep=' ')-s*np.fromstring(before.findtext('mass_center'),sep=' '))))
        errors=[]
        for m,n in zip(before.findall('.//Mesh'),body.findall('.//Mesh')):
            errors.append(float(np.max(np.abs(np.fromstring(n.findtext('scale_factors'),sep=' ')-s*np.fromstring(m.findtext('scale_factors'),sep=' ')))))
        rows.append(dict(body=name,scales=s.tolist(),COM_scaling_max_m=com_error,mesh_scaling_max=max(errors,default=0.)))
    back=b.find('.//JointSet/objects/*[@name="back"]/frames/PhysicalOffsetFrame/translation')
    original=a.find('.//JointSet/objects/*[@name="back"]/frames/PhysicalOffsetFrame/translation')
    back_error=float(np.max(np.abs(np.fromstring(back.text,sep=' ')-np.asarray(scales['pelvis'])*np.fromstring(original.text,sep=' '))))
    components={}
    for label,selector in [('muscle_path_points','.//GeometryPath/PathPointSet/objects/*'),('wrap_objects','.//WrapObjectSet/objects/*'),('meshes','.//Mesh')]:
        aa=a.findall(selector);bb=b.findall(selector)
        if len(aa)!=len(bb):raise ValueError('scaled_component_count_changed/'+label)
        changed=[dict(name=x.get('name'),kind=x.tag,before=ET.tostring(x,encoding='unicode'),after=ET.tostring(y,encoding='unicode')) for x,y in zip(aa,bb) if ET.tostring(x)!=ET.tostring(y)]
        components[label]=dict(total=len(aa),changed=len(changed),changes=changed)
    passed=back_error<1e-12 and all(r['COM_scaling_max_m']<1e-12 and r['mesh_scaling_max']<1e-12 for r in rows)
    return dict(passed=passed,back_scaled_template_error_m=back_error,bodies=rows,components=components)


def native_agreement(mk,mx,domain):
    fk,q=neutral_coordinates(mk,domain);states=[q]
    for name in fk.free:
        if name in ('pelvis_tx','pelvis_ty','pelvis_tz'):continue
        for bound in domain['coordinates'][name]['range']:
            row=q.copy();row[fk.index[name]]=bound
            states.append(fk.full_coordinates(row[[fk.index[n] for n in fk.free]][None])[0])
    states=np.asarray(states);a=NativeTarget(mk,fk.names);b=NativeTarget(mx,fk.names);bodies=list(a.bodies)
    A=a.evaluate(states,bodies);B=b.evaluate(states,bodies)
    rs,ps=fk.forward(states[:,[fk.index[n] for n in fk.free]])
    pos=max(float(np.max(abs(A[:,bodies.index(n),:3,3]-ps[n]))) for n in fk.bodies)
    rot=max(float(np.max(abs(A[:,bodies.index(n),:3,:3]-rs[n]))) for n in fk.bodies)
    delta=float(np.max(abs(A-B)))
    return dict(poses=len(states),native_bodies=len(bodies),vectorized_bodies=len(fk.bodies),position_max_m=pos,rotation_matrix_max=rot,
        MK_MX_native_max=delta,passed=bool(pos<=1e-10 and rot<=1e-10 and delta<1e-12))


def muscle_lines(native):
    lines=[]
    for i in range(native.model.getMuscles().getSize()):
        path=native.model.getMuscles().get(i).getGeometryPath().getCurrentPath(native.state)
        points=np.array([vec(path.get(j).getLocationInGround(native.state)) for j in range(path.getSize())])
        if len(points)>1:lines.append(points)
    return lines


def draw_model(ax,native,geometry,q,ground_align=True,limits=None):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection,Line3DCollection
    clouds,T=transform_meshes(native,geometry,q)
    shift=T['pelvis'][:3,3].copy();shift[1]=0.
    if ground_align:shift[1]=min(v[:,1].min() for g,v in zip(geometry,clouds) if g['body'].startswith(('calcn','toes')))
    for g,v in zip(geometry,clouds):
        p=(v-shift)[:,[0,2,1]];faces=g['faces'];stride=max(1,len(faces)//350)
        color='#e8d9b5' if g['body']!='torso' else '#cbbf9b'
        ax.add_collection3d(Poly3DCollection(p[faces[::stride]],facecolor=color,edgecolor='none',alpha=.88))
    lines=[(p-shift)[:,[0,2,1]] for p in muscle_lines(native)]
    ax.add_collection3d(Line3DCollection(lines,colors='#aa3045',linewidths=.5,alpha=.45))
    com=vec(native.model.calcMassCenterPosition(native.state))-shift
    back=T['torso'][:3,3]-shift
    ax.scatter([com[0]],[com[2]],[com[1]],c='#0086b8',s=30,label='whole COM')
    ax.scatter([back[0]],[back[2]],[back[1]],c='#ef8a1f',s=24,label='L5/S1')
    limits=limits or (-.65,.65,-.65,.65,0,2.15)
    ax.set_xlim(*limits[:2]);ax.set_ylim(*limits[2:4]);ax.set_zlim(*limits[4:]);ax.set_box_aspect((1.3,1.3,limits[5]-limits[4]))
    ax.set_xlabel('forward (m)',fontsize=7);ax.set_ylabel('right (m)',fontsize=7);ax.set_zlabel('up (m)',fontsize=7)
    ax.tick_params(labelsize=6);ax.set_proj_type('ortho')


def render_neutral(dest,models,domain):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    native=[]
    for label,ref in models:
        fk,q=neutral_coordinates(ref,domain);native.append((label,NativeTarget(ref,fk.names),meshes(ref['path']),q))
    refs=[]
    for view,azim in [('front',0),('side',90),('back',180)]:
        fig=plt.figure(figsize=(12,7),facecolor='white')
        for i,(label,n,g,q) in enumerate(native):
            ax=fig.add_subplot(1,len(native),i+1,projection='3d');draw_model(ax,n,g,q)
            ax.view_init(elev=0,azim=azim);ax.set_title(label,fontsize=11)
        fig.suptitle('Actual scaled VTP meshes + native muscle paths | same metre scale | soles aligned',fontsize=10)
        fig.tight_layout();path=Path(dest)/('neutral_'+view+'.png')
        if path.exists():raise FileExistsError(path)
        fig.savefig(path,dpi=145);plt.close(fig);refs.append(asset(path))
    return refs


def render_motion(dest,old_ref,new_ref,domain,oldq,newq,time):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    import io
    names=TargetFK(new_ref,domain).names
    models=[(NativeTarget(ref,names),meshes(ref['path'])) for ref in (old_ref,new_ref)]
    ids=np.unique(np.linspace(0,len(time)-1,24,dtype=int));images=[]
    for index in ids:
        fig=plt.figure(figsize=(8,5),facecolor='white')
        for k,((native,geometry),q,label) in enumerate(zip(models,(oldq,newq),('old Protocol D','Protocol D v2'))):
            ax=fig.add_subplot(1,2,k+1,projection='3d');draw_model(ax,native,geometry,q[index]);ax.view_init(elev=7,azim=35);ax.set_title(label,fontsize=10)
        fig.suptitle(f'Native pose / actual meshes and muscles | t={time[index]:.3f}s | comparison preview',fontsize=9)
        fig.tight_layout();buf=io.BytesIO();fig.savefig(buf,format='png',dpi=95);plt.close(fig);buf.seek(0)
        images.append(Image.open(buf).convert('RGB'))
    path=Path(dest)/'motion_comparison.gif'
    if path.exists():raise FileExistsError(path)
    duration=max(80,min(350,int((time[-1]-time[0])*1000/len(ids))))
    images[0].save(path,save_all=True,append_images=images[1:],duration=duration,loop=0)
    return asset(path)
