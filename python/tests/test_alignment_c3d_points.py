from pathlib import Path
import struct
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.c3d_points import IntelIntegerPoints,IntelFloatPoints


def source(frame_count=3,frame_kind=4,floating=False):
    records=[]
    def add(name,group,data):
        records.append(struct.pack('<bb',len(name),group)+name.encode()+struct.pack('<H',len(data)+2)+data)
    def parameter(name,group,kind,dims,payload):
        add(name,group,struct.pack('<bB',kind,len(dims))+bytes(dims)+payload+b'\0')
    add('POINT',-1,b'\0');add('ANALOG',-2,b'\0')
    for name,value in [('USED',3),('DATA_START',3)]:parameter(name,1,2,[],struct.pack('<H',value))
    parameter('FRAMES',1,frame_kind,[],struct.pack('<f' if frame_kind==4 else '<H',frame_count))
    parameter('SCALE',1,4,[],struct.pack('<f',-.125 if floating else .125))
    parameter('RATE',1,4,[],struct.pack('<f',240.))
    parameter('UNITS',1,-1,[2],b'mm');parameter('LABELS',1,-1,[1,3],b'ABC')
    parameter('USED',2,2,[],struct.pack('<H',2 if floating else 0))
    if floating:
        parameter('RATE',2,4,[],struct.pack('<f',480.))
        parameter('DESCRIPTIONS',2,-1,[8,0],b'')
    raw=bytearray(1024+int(frame_count)*(16*4 if floating else 3*8));raw[0:2]=bytes([2,80])
    struct.pack_into('<4H',raw,2,3,4 if floating else 0,1,int(frame_count))
    struct.pack_into('<fHHf',raw,12,-.125 if floating else .125,3,2 if floating else 0,240.)
    raw[512:516]=bytes([0,0,1,84]);params=b''.join(records)+b'\0\0';raw[516:516+len(params)]=params
    words=np.arange(int(frame_count)*3*4,dtype='<i2').reshape(-1,3,4);words[0,0,0]=-27;words[0,1,3]=-1
    if floating:
        words=words.astype('<f4');payload=np.c_[words.reshape(-1,12),np.full((int(frame_count),4),9999.,dtype='<f4')]
        raw[1024:]=payload.astype('<f4').tobytes()
    else:raw[1024:]=words.tobytes()
    return bytes(raw),words


class C3DPoints(unittest.TestCase):
    def test_float_frames_integer_points_missing_origin_and_oracle_copy(self):
        raw,words=source();decoded=IntelIntegerPoints(raw)
        np.testing.assert_array_equal(decoded.points,words[...,:3].astype(float)*.000125)
        self.assertFalse(decoded.valid[0,1]);self.assertTrue(decoded.valid[0,0])
        changed,edits=decoded.sdk_compatible_metadata_copy()
        self.assertEqual(changed[1024:],raw[1024:]);self.assertEqual(edits[0]['same_value'],3)
        value=decoded.parameters['POINT:FRAMES'].value_offset
        self.assertEqual(changed[value+2],raw[value+4]+2)
        self.assertEqual(value+3+changed[value+2],value+5+raw[value+4])
        again=IntelIntegerPoints(changed);np.testing.assert_array_equal(again.points,decoded.points)
        self.assertEqual(decoded.names,['A','B','C'])

    def test_unsigned_frames_not_signed_negative(self):
        raw,_=source(40000,2);decoded=IntelIntegerPoints(raw)
        self.assertEqual(decoded.frames,40000)
        self.assertEqual(decoded.sdk_compatible_metadata_copy(),(raw,[]))

    def test_bad_source_not_silently_fixed(self):
        raw,_=source()
        for edited in [raw[:-1],bytes([*raw[:2],4,*raw[3:]])]:
            with self.assertRaises(ValueError):IntelIntegerPoints(edited)
        edited=bytearray(raw);edited[515]=85
        with self.assertRaises(ValueError):IntelIntegerPoints(edited)

    def test_float_points_analog_stride_and_empty_auxiliary_parameters(self):
        raw,words=source(floating=True);decoded=IntelFloatPoints(raw)
        np.testing.assert_array_equal(decoded.points,words[...,:3].astype(float)*.001)
        self.assertFalse(decoded.valid[0,1]);self.assertEqual(decoded.analog_values_per_point_frame,4)
        np.testing.assert_array_equal(decoded.times,np.arange(3)/240.)
        corrupted=bytearray(raw);struct.pack_into('<H',corrupted,4,2)
        with self.assertRaises(ValueError):IntelFloatPoints(corrupted)
        with self.assertRaises(ValueError):IntelFloatPoints(raw[:-1])


if __name__=='__main__':unittest.main()
