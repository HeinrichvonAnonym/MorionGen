"""Strict Intel integer-point C3D reader for the original Andy MVN exports.

POINT:FRAMES may legally be float32 or uint16. This is deliberately not a
general analog/DEC/long-frame C3D reader; unsupported encodings fail explicitly.
The raw point payload is never repaired. See c3d.org's frame-count and integer
3D data specifications, bound in the source registration.
"""
from __future__ import annotations
from dataclasses import dataclass
import struct
import numpy as np


@dataclass(frozen=True)
class Parameter:
    kind: int
    dimensions: tuple
    payload: bytes
    type_offset: int
    value_offset: int

    def number(self, unsigned=False):
        if self.dimensions and np.prod(self.dimensions)!=1:
            raise ValueError('Scalar source parameter required')
        code={1:'B' if unsigned else 'b',2:'H' if unsigned else 'h',4:'f'}.get(self.kind)
        if code is None:raise ValueError('Numeric source parameter required')
        return struct.unpack('<'+code,self.payload)[0]

    def strings(self):
        if self.kind!=-1 or not self.dimensions or len(self.dimensions)>2:
            raise ValueError('Source character array required')
        width=self.dimensions[0]
        return [self.payload[i:i+width].decode('ascii').rstrip(' \x00')
                for i in range(0,len(self.payload),width)]


def parameters(raw, allow_empty=False):
    if len(raw)<512 or raw[1]!=80 or raw[0]<2:raise ValueError('Invalid C3D header')
    begin=(raw[0]-1)*512
    if len(raw)<begin+4 or raw[begin+3]!=84:raise ValueError('Only Intel C3D encoding is registered')
    end=begin+raw[begin+2]*512
    if end>len(raw):raise ValueError('Truncated C3D parameters')
    pos=begin+4;groups={};values={}
    while pos+2<=end:
        size,group=struct.unpack_from('<bb',raw,pos)
        if size==0 or group==0:break
        pos+=2;name=raw[pos:pos+abs(size)].decode('ascii');pos+=abs(size)
        if pos+2>end:raise ValueError('Truncated parameter name')
        jump=struct.unpack_from('<H',raw,pos)[0];next_pos=pos+jump;pos+=2
        if jump and (next_pos<pos or next_pos>end):raise ValueError('Invalid parameter offset')
        record_end=next_pos if jump else end
        if group<0:
            if -group in groups or name in groups.values():raise ValueError('Duplicate source group')
            groups[-group]=name
        else:
            kind,ndim=struct.unpack_from('<bB',raw,pos);type_offset=pos;pos+=2
            dimensions=tuple(raw[pos:pos+ndim]);pos+=ndim
            if kind not in (-1,1,2,4) or ndim>7 or (not allow_empty and any(v==0 for v in dimensions)):
                raise ValueError('Invalid parameter type/dimensions')
            count=int(np.prod(dimensions)) if dimensions else 1
            length=abs(kind)*count
            if pos+length>=record_end:raise ValueError('Truncated parameter value/description')
            key=(group,name)
            if key in values:raise ValueError('Duplicate source parameter')
            values[key]=Parameter(kind,dimensions,raw[pos:pos+length],type_offset,pos)
        if jump==0:break
        pos=next_pos
    if any(g not in groups for g,_ in values):raise ValueError('Parameter has no source group')
    return {groups[g]+':'+n:p for (g,n),p in values.items()}


class IntelFloatPoints:
    """Independent original float-point bytes, skipping declared analog records.

    Zero-length auxiliary event/analysis parameters are legal. Required POINT
    parameters still have strict nonempty extents. No analog value, inferred
    joint centre, gap filling or camera residual becomes anatomical truth.
    """
    def __init__(self,raw):
        self.parameters=parameters(raw,allow_empty=True);p=self.parameters
        count,analog,first,last=struct.unpack_from('<4H',raw,2)
        scale,start,subframes,rate=struct.unpack_from('<fHHf',raw,12)
        frames=p['POINT:FRAMES'].number(unsigned=True)
        if not np.isfinite(frames) or frames!=int(frames) or not 1<=frames<65535:
            raise ValueError('Unsupported original point frame range')
        if (count<1 or first<1 or scale>=0 or not np.isfinite(scale) or not np.isfinite(rate) or rate<=0
                or count!=p['POINT:USED'].number(unsigned=True) or last-first+1!=frames
                or scale!=p['POINT:SCALE'].number() or rate!=p['POINT:RATE'].number()
                or start!=p['POINT:DATA_START'].number(unsigned=True)):
            raise ValueError('Contradictory float-point source metadata')
        used=p['ANALOG:USED'].number(unsigned=True)
        if analog!=used*subframes or (analog and p['ANALOG:RATE'].number()!=rate*subframes):
            raise ValueError('Original analog interleave metadata differs')
        self.names=p['POINT:LABELS'].strings()
        if len(self.names)!=count or len(set(self.names))!=count or not all(self.names):raise ValueError('Ambiguous point column labels')
        units=p['POINT:UNITS'].strings()
        if units not in (['m'],['mm']):raise ValueError('Unregistered point units')
        offset=(start-1)*512;stride=count*4+analog;needed=int(frames)*stride*4
        parameter_end=(raw[0]-1+raw[(raw[0]-1)*512+2])*512
        if offset<parameter_end or offset+needed>len(raw):raise ValueError('Truncated or overlapping float point bytes')
        words=np.frombuffer(raw,dtype='<f4',count=int(frames)*stride,offset=offset).reshape(int(frames),stride)
        self.source_values=words[:,:count*4].reshape(int(frames),count,4).copy()
        self.points=self.source_values[:,:,:3].astype(float)*({'m':1.,'mm':.001}[units[0]])
        self.valid=(self.source_values[:,:,3]>=0)&np.isfinite(self.points).all(-1)
        self.rate=rate;self.times=(np.arange(int(frames))+first-1)/rate
        self.units=units[0];self.frames=int(frames);self.analog_values_per_point_frame=analog


class IntelIntegerPoints:
    def __init__(self,raw):
        self.raw=raw;self.parameters=parameters(raw);p=self.parameters
        self.count=int(p['POINT:USED'].number(unsigned=True))
        self.scale=float(p['POINT:SCALE'].number())
        count=p['POINT:FRAMES'].number(unsigned=True)
        if not np.isfinite(count) or count!=int(count) or not 1<=count<65535:
            raise ValueError('Nonintegral or unsupported long source frame count')
        self.frames=int(count);self.data_offset=(int(p['POINT:DATA_START'].number(unsigned=True))-1)*512
        header_count,analog,first,last=struct.unpack_from('<4H',raw,2)
        header_scale=struct.unpack_from('<f',raw,12)[0]
        header_data=struct.unpack_from('<H',raw,16)[0]
        self.rate=float(struct.unpack_from('<f',raw,20)[0]);self.first=first
        if (not np.isfinite(self.scale) or self.scale<=0 or not np.isfinite(self.rate) or self.rate<=0
                or self.count<1 or first<1 or header_count!=self.count or header_scale!=self.scale
                or header_data*512-512!=self.data_offset or last-first+1!=self.frames):
            raise ValueError('Unsupported or contradictory C3D point header')
        if analog!=0 or p['ANALOG:USED'].number(unsigned=True)!=0:
            raise ValueError('Analog interleaving is outside this registered reader')
        if 'POINT:RATE' in p and p['POINT:RATE'].number()!=self.rate:raise ValueError('Source rates disagree')
        self.names=p['POINT:LABELS'].strings()
        if len(self.names)!=self.count or len(set(self.names))!=self.count:raise ValueError('Ambiguous point labels')
        units=p['POINT:UNITS'].strings()
        if units!=['mm']:raise ValueError('Original source must explicitly declare millimetres')
        parameter_end=(raw[0]-1+raw[(raw[0]-1)*512+2])*512
        length=self.frames*self.count*8
        if self.data_offset<parameter_end or self.data_offset+length>len(raw):raise ValueError('Truncated/overlapping point payload')
        self.words=np.frombuffer(raw,dtype='<i2',count=self.frames*self.count*4,offset=self.data_offset).reshape(self.frames,self.count,4)
        self.points=self.words[...,:3].astype(float)*self.scale*.001
        self.valid=self.words[...,3]>=0
        self.quantization_step_m=self.scale*.001
        self.times=(np.arange(self.frames)+self.first-1)/self.rate

    def sdk_compatible_metadata_copy(self):
        """Encode the same legal frame count for ezc3d's integer-only parser.

        Only a temporary oracle copy changes. Every point byte and file offset
        stays identical; its identity and exact edit are recorded by the caller.
        This is not a correction to observations or the original source file.
        """
        param=self.parameters['POINT:FRAMES']
        if param.kind==2:return self.raw,[]
        if param.kind!=4 or param.dimensions:raise ValueError('Unsupported oracle metadata conversion')
        edited=bytearray(self.raw);edited[param.type_offset]=2
        description_size=self.raw[param.value_offset+4]
        if description_size>253:raise ValueError('No room for lossless oracle metadata description')
        edited[param.value_offset:param.value_offset+5]=(struct.pack('<H',self.frames)
            +bytes([description_size+2])+b'f4')
        if edited[self.data_offset:]!=self.raw[self.data_offset:]:raise AssertionError('Oracle point payload changed')
        return bytes(edited),[{'parameter':'POINT:FRAMES','from':'float32','to':'uint16',
                             'same_value':self.frames,'type_offset':param.type_offset,
                             'value_offset':param.value_offset,'original_source_changed':False}]
