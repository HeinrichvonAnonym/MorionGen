"""Read-only OpenCap member authorization, source clocks and native tables.

Archive inventories are metadata. Payload authorization precedes ZipFile.open;
excluded actors, quarantined motions, video and publisher-derived ID are denied.
"""
import hashlib
import io
import re
import zipfile
import numpy as np
from .s8_core2b_access import ARCHIVE, OUT, ROOT, require_subject, read, asset, write

DISPOSITION = ROOT/'config/evalkit_osim_alignment_v1/opencap_optical_disposition_v2.json'


def roster():
    d=read(DISPOSITION)
    rows=d['records'] if 'records' in d else d['rows']
    return rows


def formal(row):
    return row['actor_id'] in ['opencap/subject'+str(x) for x in (3,4,5,9,10,11)] and row['decision']=='retained' and not row['motion'].startswith('static')


class SourceArchive:
    def __init__(self):
        self.allowed={(r['actor_id'].split('/')[1],r['motion']) for r in roster() if formal(r)}
        self.z=zipfile.ZipFile(ARCHIVE);self.receipts=[]

    def authorize(self,member):
        p=member.split('/')
        if len(p)<3 or p[0]!='LabValidation_withoutVideos' or not re.fullmatch('subject[0-9]+',p[1]) or '..' in p:
            raise PermissionError('X4.2_member_not_authorized')
        require_subject(int(p[1][7:]))
        suffix='/'.join(p[2:]);ok=suffix=='sessionMetadata.yaml'
        if suffix.startswith('OpenSimData/Mocap/Model/'):
            ok=suffix.endswith('_scaled.osim') or suffix.endswith('_setup_scale.xml')
        for sid,motion in self.allowed:
            if sid!=p[1]:continue
            if suffix in ('ForceData/'+motion+'_forces.mot','MarkerData/Mocap/'+motion+'.trc',
                'OpenSimData/Mocap/IK/'+motion+'.mot','OpenSimData/Mocap/IK/'+motion+'_setup_ik.xml',
                'OpenSimData/Mocap/ID/'+motion+'_setup_externalLoads.xml','OpenSimData/Mocap/ID/'+motion+'_setup_id.xml'):
                ok=True;break
        if not ok:raise PermissionError('X4.2_member_not_authorized')
        return member

    def get(self,member):
        self.authorize(member)
        data=self.z.read(member)
        self.receipts.append(dict(member=member,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        return data

    def save(self,member):
        data=self.get(member);dest=OUT/'source'/member
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if dest.read_bytes()!=data:raise ValueError('source_copy_changed')
        else:dest.write_bytes(data)
        return dest


def table(data):
    lines=data.decode('utf-8-sig').splitlines();end=next(i for i,s in enumerate(lines) if s.strip().lower()=='endheader')
    columns=lines[end+1].split();values=np.loadtxt(io.StringIO('\n'.join(lines[end+2:])),ndmin=2)
    if values.shape[1]!=len(columns) or not np.all(np.diff(values[:,0])>0):raise ValueError('invalid_native_table')
    return columns,values,'\n'.join(lines[:end])


def clock(t):
    d=np.diff(t);step=float(np.median(d));hz=round(1/step)
    nominal=t[0]+np.arange(len(t))/hz
    return dict(frames=len(t),start=float(t[0]),end=float(t[-1]),median_dt=step,nominal_hz=hz,
        min_dt=float(d.min()),max_dt=float(d.max()),nominal_clock_max_error_s=float(abs(t-nominal).max()),
        quantized=bool(np.ptp(d)>1e-8),clock_policy='original serialized times; no shift or force-fit')
