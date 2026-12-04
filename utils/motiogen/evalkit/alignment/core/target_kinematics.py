"""Read-only vectorized FK/Jacobians for the registered Rajagopal joint family.

The native OpenSim reader is the independent check. Patella bodies are omitted
from the fitting objective, never deleted from the model; their coupled state
is set explicitly and all 22 bodies remain available in native readback.
"""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from ._io import verify_asset
from .handoff_contract import parse_model, verify_model


def skew(a):
    a = np.asarray(a); z = np.zeros(a.shape[:-1]+(3,3))
    z[...,0,1],z[...,0,2] = -a[...,2],a[...,1]
    z[...,1,0],z[...,1,2] = a[...,2],-a[...,0]
    z[...,2,0],z[...,2,1] = -a[...,1],a[...,0]
    return z


def axis_rotation(axis, angle):
    k=skew(np.asarray(axis,float)); angle=np.asarray(angle)
    return np.eye(3)+np.sin(angle)[...,None,None]*k+(1-np.cos(angle))[...,None,None]*(k@k)


def _vec(node, tag):
    return np.fromstring(node.findtext(tag) or '0 0 0',sep=' ')


def _function(node):
    if node.tag == 'Constant':
        return np.array([float(node.findtext('value'))])
    if node.tag in ('LinearFunction','PolynomialFunction'):
        return np.fromstring(node.findtext('coefficients'),sep=' ')
    if node.tag == 'MultiplierFunction':
        factor=float(node.findtext('scale')); f=next(c for c in node if c.tag!='scale')
        if f.tag=='function':f=next(iter(f))
        return factor*_function(f)
    raise ValueError('Unsupported fitting function: '+node.tag)


class TargetFK:
    def __init__(self, model_ref, contract):
        verify_asset(model_ref)
        issues=verify_model(model_ref['path'],contract)
        if issues:raise ValueError(issues)
        self.ref=model_ref; self.contract=contract
        parsed=parse_model(model_ref['path']); self.couplers=parsed['couplers']
        self.names=list(parsed['coordinates']); self.index={n:i for i,n in enumerate(self.names)}
        self.defaults=np.array([contract['coordinates'][n]['default_value'] for n in self.names])
        dependent={r['dependent'] for r in self.couplers.values()}
        self.free=[n for n in self.names if not contract['coordinates'][n]['locked'] and n not in dependent]
        self.fi={n:i for i,n in enumerate(self.free)}
        self.lo=np.array([contract['coordinates'][n]['range'][0] for n in self.free])
        self.hi=np.array([contract['coordinates'][n]['range'][1] for n in self.free])
        root=ET.parse(model_ref['path']).getroot().find('Model'); self.joints=[]
        for j in root.find('JointSet/objects'):
            if j.get('name').startswith('patellofemoral_'):continue
            frames={f.get('name'):f for f in j.findall('frames/PhysicalOffsetFrame')}
            a=frames[j.findtext('socket_parent_frame')]; b=frames[j.findtext('socket_child_frame')]
            parent=a.findtext('socket_parent').split('/')[-1]; child=b.findtext('socket_parent').split('/')[-1]
            record={'name':j.get('name'),'parent':parent,'child':child,
                'rp':Rotation.from_euler('XYZ',_vec(a,'orientation')).as_matrix(),
                'rc':Rotation.from_euler('XYZ',_vec(b,'orientation')).as_matrix(),
                'tp':_vec(a,'translation'),'tc':_vec(b,'translation'),'axes':[]}
            if j.tag=='CustomJoint':
                for ax in j.find('SpatialTransform'):
                    coord=(ax.findtext('coordinates') or '').strip()
                    f=next(x for x in ax if x.tag not in ('coordinates','axis'))
                    if f.tag=='function':f=next(iter(f))
                    record['axes'].append((ax.get('name').startswith('rotation'),_vec(ax,'axis'),coord,_function(f)))
            else:
                cs=[x.get('name') for x in j.iter('Coordinate')]
                axes=[[0,0,1]] if j.tag=='PinJoint' else [[1,0,0],[0,1,0]] if j.tag=='UniversalJoint' else None
                if axes is None or len(cs)!=len(axes):raise ValueError('Unsupported joint '+j.tag)
                record['axes']=[(True,np.array(v,float),c,np.array([1.,0.])) for c,v in zip(cs,axes)]
            self.joints.append(record)
        self.bodies=[j['child'] for j in self.joints]

    def full_coordinates(self,x):
        q=np.broadcast_to(self.defaults,(len(x),len(self.names))).copy()
        for n,i in self.fi.items():q[:,self.index[n]]=x[:,i]
        for rule in self.couplers.values():
            f=rule['function']; assert f['type']=='LinearFunction' and len(rule['independent'])==1
            q[:,self.index[rule['dependent']]]=np.polyval(f['coefficients'],q[:,self.index[rule['independent'][0]]])*rule['scale_factor']
        return q

    def forward(self,x,jacobian=False):
        x=np.asarray(x,float); n=len(x); d=len(self.free)
        rs={'ground':np.broadcast_to(np.eye(3),(n,3,3))}; ps={'ground':np.zeros((n,3))}
        ws={'ground':np.zeros((n,d,3))}; js={'ground':np.zeros((n,d,3))}
        for j in self.joints:
            parent=j['parent'];rp=rs[parent]@j['rp']
            rot=np.broadcast_to(np.eye(3),(n,3,3)).copy(); tr=np.zeros((n,3))
            w=np.zeros((n,d,3)); dt=np.zeros_like(w)
            for is_rot,axis,coord,coeff in j['axes']:
                a=x[:,self.fi[coord]] if coord in self.fi else np.full(n,self.defaults[self.index[coord]] if coord else 0.)
                v=np.polyval(coeff,a); deriv=np.polyval(np.polyder(coeff),a) if len(coeff)>1 else np.zeros(n)
                if is_rot:
                    if jacobian and coord in self.fi:w[:,self.fi[coord]]+=np.einsum('nij,j->ni',rot,axis)*deriv[:,None]
                    rot=rot@axis_rotation(axis,v)
                else:
                    tr+=v[:,None]*axis
                    if jacobian and coord in self.fi:dt[:,self.fi[coord]]+=deriv[:,None]*axis
            name=j['child'];rs[name]=rp@rot@j['rc'].T
            delta=np.einsum('nij,j->ni',rs[parent],j['tp'])+np.einsum('nij,nj->ni',rp,tr)
            child_offset=np.einsum('nij,j->ni',rs[name],j['tc'])
            ps[name]=ps[parent]+delta-child_offset
            if jacobian:
                ws[name]=ws[parent]+np.einsum('nij,ndj->ndi',rp,w)
                js[name]=js[parent]+np.cross(ws[parent],delta[:,None])+np.einsum('nij,ndj->ndi',rp,dt)-np.cross(ws[name],child_offset[:,None])
        return (rs,ps,ws,js) if jacobian else (rs,ps)

    def canonical(self,x,segments,jacobian=False):
        result=self.forward(x,jacobian); rs,ps=result[:2]; names=list(segments)
        rotations=[];positions=[];angular=[];linear=[]
        for name in names:
            spec=segments[name]; b=spec['body']; t=np.asarray(spec['local_frame']); offset=rs[b]@t[:3,3]
            rotations.append(rs[b]@t[:3,:3]);positions.append(ps[b]+offset)
            if jacobian:
                angular.append(result[2][b]);linear.append(result[3][b]+np.cross(result[2][b],offset[:,None]))
        r,p=np.stack(rotations,1),np.stack(positions,1)
        return (r,p,np.stack(angular,1),np.stack(linear,1)) if jacobian else (r,p)


class NativeTarget:
    def __init__(self,model_ref,names):
        import opensim as osim
        verify_asset(model_ref);osim.Logger.setLevelString('error')
        self.model=osim.Model(model_ref['path']);self.state=self.model.initSystem()
        self.cs=[self.model.getCoordinateSet().get(n) for n in names]
        self.bodies={self.model.getBodySet().get(i).getName():self.model.getBodySet().get(i) for i in range(self.model.getBodySet().getSize())}

    def evaluate(self,q,bodies):
        t=np.broadcast_to(np.eye(4),(len(q),len(bodies),4,4)).copy()
        for i,values in enumerate(q):
            for c,v in zip(self.cs,values):c.setValue(self.state,float(v),False)
            self.model.realizePosition(self.state)
            for k,name in enumerate(bodies):
                f=self.bodies[name].getTransformInGround(self.state); rot=f.R();pos=f.p()
                t[i,k,:3,:3]=[[rot.get(a,b) for b in range(3)] for a in range(3)]
                t[i,k,:3,3]=[pos.get(a) for a in range(3)]
        return t
