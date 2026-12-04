"""Independent evaluation of source-declared CustomJoint and PinJoint transforms.

The cubic interpolant is solved from continuity and the published SimmSpline
third-divided-difference endpoint conditions. Extrapolation is endpoint-linear.
Definition: opensim-core 4.5.2, OpenSim/Common/SimmSpline.cpp. This implementation
uses a dense second-derivative system, not OpenSim/Nimble function evaluation.
"""
from __future__ import annotations
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


class SourceSpline:
    def __init__(self,x,y):
        self.x=np.asarray(x,float);self.y=np.asarray(y,float);n=len(self.x)
        if n<2 or self.y.shape!=self.x.shape or not np.isfinite([self.x,self.y]).all() or np.any(np.diff(self.x)<=0):
            raise ValueError('Strictly increasing finite source spline knots required')
        h=np.diff(self.x);slopes=np.diff(self.y)/h
        if n==2:self.second=np.zeros(n)
        else:
            matrix=np.zeros((n,n));rhs=np.zeros(n)
            for i in range(1,n-1):
                matrix[i,i-1:i+2]=[h[i-1],2*(h[i-1]+h[i]),h[i]]
                rhs[i]=6*(slopes[i]-slopes[i-1])
            matrix[0,:2]=[-1,1];matrix[-1,-2:]=[-1,1]
            if n>3:
                second_difference=np.diff(slopes)/(self.x[2:]-self.x[:-2])
                third_difference=np.diff(second_difference)/(self.x[3:]-self.x[:-3])
                rhs[0]=6*h[0]*third_difference[0];rhs[-1]=6*h[-1]*third_difference[-1]
            self.second=np.linalg.solve(matrix,rhs)
        self.left_slope=slopes[0]-h[0]*(2*self.second[0]+self.second[1])/6
        self.right_slope=slopes[-1]+h[-1]*(self.second[-2]+2*self.second[-1])/6

    def __call__(self,q):
        q=np.asarray(q,float);i=np.clip(np.searchsorted(self.x,q)-1,0,len(self.x)-2)
        h=self.x[i+1]-self.x[i];b=(q-self.x[i])/h;a=1-b
        values=(a*self.y[i]+b*self.y[i+1]
                +((a*a*a-a)*self.second[i]+(b*b*b-b)*self.second[i+1])*h*h/6)
        return np.where(q<self.x[0],self.y[0]+self.left_slope*(q-self.x[0]),
                        np.where(q>self.x[-1],self.y[-1]+self.right_slope*(q-self.x[-1]),values))


def _function(node):
    if node.tag=='Constant':
        value=float(node.findtext('value'));return lambda q:np.full_like(np.asarray(q,float),value)
    if node.tag=='LinearFunction':
        slope,intercept=map(float,node.findtext('coefficients').split());return lambda q:slope*np.asarray(q)+intercept
    if node.tag=='PolynomialFunction':
        coefficients=np.fromstring(node.findtext('coefficients'),sep=' ')
        if not len(coefficients) or not np.isfinite(coefficients).all():raise ValueError('Finite original polynomial coefficients required')
        # OpenSim PolynomialFunction stores highest power first. This differs
        # from numpy.polynomial.Polynomial's default ascending convention.
        return lambda q:np.polyval(coefficients,np.asarray(q,float))
    if node.tag=='MultiplierFunction':
        f=_function(list(node.find('function'))[0]);scale=float(node.findtext('scale'));return lambda q:scale*f(q)
    if node.tag=='SimmSpline':
        return SourceSpline(np.fromstring(node.findtext('x'),sep=' '),np.fromstring(node.findtext('y'),sep=' '))
    raise ValueError('Unsupported source function: '+node.tag)


def _axis_rotation(axis,value):
    x,y,z=axis;skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(value)[...,None,None]*skew+(1-np.cos(value))[...,None,None]*(skew@skew)


def offset_frame(frame):
    position=np.fromstring(frame.findtext('translation'),sep=' ')
    orientation=np.fromstring(frame.findtext('orientation'),sep=' ')
    if position.shape!=(3,) or orientation.shape!=(3,) or not np.isfinite([position,orientation]).all():
        raise ValueError('Explicit finite source offset-frame position and orientation required')
    return position,Rotation.from_euler('XYZ',orientation).as_matrix()


class DependentJoint:
    def __init__(self,node):
        if node.tag!='CustomJoint':raise ValueError('Explicit source CustomJoint required')
        frames={f.get('name'):f for f in node.findall('frames/PhysicalOffsetFrame')}
        pp=frames[node.findtext('socket_parent_frame')];cc=frames[node.findtext('socket_child_frame')]
        self.parent=pp.findtext('socket_parent').rsplit('/',1)[-1]
        self.child=cc.findtext('socket_parent').rsplit('/',1)[-1]
        self.parent_offset,self.parent_rotation=offset_frame(pp)
        self.child_offset,self.child_rotation=offset_frame(cc)
        self.axes=[]
        for node in node.findall('SpatialTransform/TransformAxis'):
            axis=np.fromstring(node.findtext('axis'),sep=' ');coordinate=node.findtext('coordinates','').strip()
            if np.count_nonzero(axis)!=1 or np.linalg.norm(axis)!=1 or len(coordinate.split())>1:
                raise ValueError('Expected a source principal axis and at most one driver')
            fn=[n for n in node if n.tag not in ('coordinates','axis')]
            if len(fn)!=1:raise ValueError('Unambiguous source axis function required')
            self.axes.append((node.get('name'),axis,coordinate,_function(fn[0])))
        if [a[0] for a in self.axes]!=[f'{kind}{i}' for kind in ('rotation','translation') for i in (1,2,3)]:
            raise ValueError('Source transform axis order is unsupported')

    def relative(self,coordinates):
        shape=np.asarray(next(iter(coordinates.values()))).shape
        rotation=np.broadcast_to(np.eye(3),shape+(3,3)).copy();translation=np.zeros(shape+(3,))
        for name,axis,coordinate,function in self.axes:
            value=function(coordinates[coordinate] if coordinate else np.zeros(shape))
            if name.startswith('rotation'):rotation=rotation@_axis_rotation(axis,value)
            else:translation+=value[...,None]*axis
        result=np.broadcast_to(np.eye(4),shape+(4,4)).copy()
        result[...,:3,:3]=self.parent_rotation@rotation@self.child_rotation.T
        result[...,:3,3]=(self.parent_offset+(self.parent_rotation@translation[...,None])[...,0]
                         -result[...,:3,:3]@self.child_offset)
        return result


class SourcePinJoint:
    """Literal one-axis source joint, including both fixed local frames."""
    def __init__(self,node):
        if node.tag!='PinJoint':raise ValueError('Explicit original PinJoint required')
        frames={f.get('name'):f for f in node.findall('frames/PhysicalOffsetFrame')}
        pp=frames[node.findtext('socket_parent_frame')];cc=frames[node.findtext('socket_child_frame')]
        self.parent=pp.findtext('socket_parent').rsplit('/',1)[-1]
        self.child=cc.findtext('socket_parent').rsplit('/',1)[-1]
        self.parent_offset,self.parent_rotation=offset_frame(pp)
        self.child_offset,self.child_rotation=offset_frame(cc)
        coordinates=node.findall('coordinates/Coordinate')
        if len(coordinates)!=1:raise ValueError('Exactly one original PinJoint coordinate required')
        self.coordinate=coordinates[0].get('name')

    def relative(self,coordinate):
        q=np.asarray(coordinate,float)
        if not np.isfinite(q).all():raise ValueError('Finite original joint states required')
        result=np.broadcast_to(np.eye(4),q.shape+(4,4)).copy()
        result[...,:3,:3]=self.parent_rotation@_axis_rotation(np.array([0.,0.,1.]),q)@self.child_rotation.T
        result[...,:3,3]=self.parent_offset-result[...,:3,:3]@self.child_offset
        return result


def dependent_source_joints(path,children):
    joints=[DependentJoint(node) for node in ET.parse(path).getroot().iter('CustomJoint')
            if any(node.findtext('socket_child_frame','').startswith(n+'_') for n in children)]
    if {j.child for j in joints}!=set(children):raise ValueError('Dependent source bodies incomplete')
    return joints
