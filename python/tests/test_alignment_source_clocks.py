import io
import struct
import json
import unittest
from unittest.mock import patch
import numpy as np
from motiogen.evalkit.alignment.source_clocks import mvnx_clock, native_clock_arrays, optical_csv_clock, frame_field, c3d_export_clock
from motiogen.evalkit.alignment.c3d_points import Parameter
from motiogen.evalkit.alignment.source_clocks import participant_version_binding


class SourceClockTests(unittest.TestCase):
    def test_historical_protocol_rejects_changed_actor_geometry_and_another_dataset(self):
        old={'id':1,'conceptrecid':'family'};new={'id':2,'conceptrecid':'family'}
        header=b'ID,body_height,setup,pain_history,handedness\n'
        a=header+b'13,170,A,Text,Left \n';b=header+b'13,170,A,Correction,Left\n'
        result=participant_version_binding(old,new,a,b)
        self.assertEqual(len(result['literal_text_corrections']),2)
        self.assertFalse(result['physical_accuracy_qualified'])
        for bad in (b.replace(b'170',b'171'),b.replace(b'13,',b'14,'),b.replace(b',A,',b',B,'),b+b.splitlines(True)[1]):
            with self.assertRaises(ValueError):participant_version_binding(old,new,a,bad)
        with self.assertRaises(ValueError):participant_version_binding(old,{**new,'conceptrecid':'other'},a,b)

    def test_original_integer_and_float_frame_words_require_exact_values(self):
        for kind,fmt in ((2,'<2H'),(4,'<2f')):
            self.assertEqual(frame_field(Parameter(kind,(2,),struct.pack(fmt,32849,0),0,0)),32849)
        for v in (32849.5,-1.,float('nan')):
            with self.assertRaises(ValueError):frame_field(Parameter(4,(2,),struct.pack('<2f',v,0),0,0))

    def rows(self):
        return [dict(type='normal', index=str(i), time=str(t), ms=str(1529331602435+t),
                     tc=f'14:20:02:{104+i}') for i,t in enumerate((0,4,8,12))]

    def test_absolute_time_and_timecode_survive_without_epoch_float_rounding(self):
        rows = self.rows()
        xml = b'<mvnx>'+b''.join(('<frame '+' '.join(f'{k}="{v}"' for k,v in r.items())+'><position>0 0 0</position></frame>').encode() for r in rows)+b'</mvnx>'
        decoded, digest, count = mvnx_clock(io.BytesIO(xml))
        self.assertEqual(decoded, rows); self.assertEqual(count, len(xml)); self.assertEqual(len(digest),64)
        arrays, report = native_clock_arrays(decoded, np.arange(4), np.array([0,4,8,12]), 240)
        self.assertEqual(arrays['absolute_ms'].dtype, np.dtype('int64'))
        self.assertEqual(arrays['absolute_ms'][0],1529331602435)
        self.assertEqual(arrays['timecode'][0], '14:20:02:104')
        self.assertTrue(report['serialized_clock_consistent'])
        self.assertFalse(report['physical_synchronization_qualified'])
        json.dumps(report, allow_nan=False)

    def test_missing_frame_wrong_relative_clock_and_absolute_drift_are_detected(self):
        with self.assertRaises(ValueError):native_clock_arrays(self.rows()[1:],np.arange(4),np.array([0,4,8,12]),240)
        with self.assertRaises(ValueError):native_clock_arrays(self.rows(),np.arange(4),np.array([0,5,8,12]),240)
        rows=self.rows(); rows[-1]['ms']=str(int(rows[-1]['ms'])+100)
        _,report=native_clock_arrays(rows,np.arange(4),np.array([0,4,8,12]),240)
        self.assertFalse(report['serialized_clock_consistent'])

    def test_csv_clock_is_preserved_and_duplicate_time_fails(self):
        prefix='NO_OF_FRAMES,2\nNO_OF_CAMERAS,12\nNO_OF_MARKERS,1\nFREQUENCY,120\nDATA_INCLUDED,3D\nMARKER_NAMES,P\ntimestamp,P X,P Y,P Z\n[s],[mm],[mm],[mm]\n'
        payload=(prefix+'1529331602.5,0,0,0\n1529331602.50833,0,0,0\n').encode()
        t,tokens,rate=optical_csv_clock(payload)
        self.assertEqual(tokens[0],'1529331602.5');self.assertEqual(rate,120)
        with self.assertRaises(ValueError):optical_csv_clock((prefix+'1,0,0,0\n1,0,0,0\n').encode())

    def test_mvnx_export_provenance_does_not_allow_another_actor_or_frame_offset(self):
        def chars(s):return Parameter(-1,(len(s),),s.encode(),0,0)
        params={'MANUFACTURER:COMPANY':chars('Xsens Technologies B.V.'),
            'MANUFACTURER:SOFTWARE':chars('Xsens MVN C3D Exporter'),'MANUFACTURER:VERSION':chars('2018.0.0'),
            'MANUFACTURER:ORIGINAL_FILENAME':chars('Participant_541_Trial_1.mvnx'),
            'TRIAL:ACTUAL_START_FIELD':Parameter(2,(2,),struct.pack('<2H',1,0),0,0),
            'TRIAL:ACTUAL_END_FIELD':Parameter(2,(2,),struct.pack('<2H',10,0),0,0),
            'POINT:FRAMES':Parameter(2,(),struct.pack('<H',10),0,0)}
        raw=bytearray(24);struct.pack_into('<HH',raw,6,1,10);struct.pack_into('<f',raw,20,240.)
        definition={'subject':{'originalFilename':r'C:\\source\\Participant_541_Trial_1.mvn'}}
        report={'first_index':0,'last_index':9,'frames':10,'rate_hz':240.}
        with patch('motiogen.evalkit.alignment.source_clocks.parameters',return_value=params):
            result=c3d_export_clock(raw,definition,report)
            self.assertEqual(result['export_input_representation'],'.mvnx')
            self.assertFalse(result['same_processing_version_proven'])
            with self.assertRaises(ValueError):c3d_export_clock(raw,definition,{**report,'first_index':1})
            params['MANUFACTURER:ORIGINAL_FILENAME']=chars('Participant_909_Trial_1.mvnx')
            with self.assertRaises(ValueError):c3d_export_clock(raw,definition,report)
