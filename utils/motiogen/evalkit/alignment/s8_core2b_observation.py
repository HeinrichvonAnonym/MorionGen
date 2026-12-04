"""Source-only contact states, seat censoring, clocks and wrench transport."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.signal import resample_poly
from fractions import Fraction
from .core.s8_core2a_math import runs,interpolate_segments
from .optical_sources import trc_points
from .s8_core2b_source import table
from .s8_core2b_access import OUT,read,verify,require_subject
from functools import lru_cache

FOOT_NAMES=(('L_calc','L_toe','L_5meta'),('r_calc','r_toe','r_5meta'))


def force_wrench(path,xml):
    names,v,header=table(path.read_bytes());entries=list(ET.parse(xml).iter('ExternalForce'))
    w=np.zeros((len(v),2,6));sources=[]
    for side,name in enumerate(('calcn_l','calcn_r')):
        fs=[f for f in entries if f.findtext('applied_to_body')==name]
        if len(fs)!=1:raise ValueError('ambiguous_source_ownership')
        f=fs[0]
        if any(f.findtext(k)!='ground' for k in ('force_expressed_in_body','point_expressed_in_body')):raise ValueError('nonworld_source_load')
        vectors=[v[:,[names.index(f.findtext(k)+a) for a in 'xyz']] for k in ('force_identifier','point_identifier','torque_identifier')]
        F,p,T=vectors;w[:,side,:3]=F;w[:,side,3:]=T+np.cross(p,F)
        sources.append(dict(body=name,force_identifier=f.findtext('force_identifier'),point_y_values=np.unique(p[:,1]).tolist()))
    third=[i for i,n in enumerate(names) if n.startswith('3_ground_')]
    return v[:,0],w,dict(bindings=sources,third_channel_present=bool(third),third_all_zero=bool(third and np.all(v[:,third]==0)),header=header)


def optical(path):
    o=trc_points(path.read_bytes())
    if 'LabValidation_withoutVideos' in path.parts:
        sid=path.parts[path.parts.index('LabValidation_withoutVideos')+1];require_subject(int(sid[7:]))
        ref=quality_index()[(sid,path.stem)];verify(ref)
        with np.load(ref['path'],allow_pickle=False) as z:apply_quality(o,z['reasons'],z['names'].tolist(),z['times'])
    ix=[[o['names'].index(n) for n in ns] for ns in FOOT_NAMES]
    foot=o['points'][:,ix]
    pelvis=o['points'][:,[o['names'].index(n) for n in ('r.ASIS','L.ASIS','r.PSIS','L.PSIS')]].mean(1)
    return o,foot,pelvis


def chair_window(pelvis_y,upright_y,knee_degrees,foot_force_y,bw):
    """No chair force is inferred from the all-zero third source column."""
    return (pelvis_y>=upright_y-.05)&(np.abs(knee_degrees)<30).all(1)&(foot_force_y>20).all(1)&(foot_force_y.sum(1)>.5*bw)


def tristate(force,clearance,optical_valid):
    code=np.full(force.shape[:2],-1,np.int8)
    measured=(force[:,:,1]>20)&optical_valid[:,None]
    air=(clearance>.02)&optical_valid[:,None]&np.isfinite(force).all(2)&(np.max(abs(force),axis=2)==0)
    code[measured]=1;code[air]=0
    return code


def anti_alias(t,w,target,eligible):
    """No force filtering beyond eligible segment endpoints; keep reflection flags."""
    out=np.full((len(target),2,6),np.nan);edges=np.zeros(len(target),bool)
    hz=round(1/np.median(np.diff(t)));ratio=Fraction(250,hz)
    for lo,hi in runs(eligible):
        ids=np.flatnonzero((t>=target[lo]-1e-10)&(t<=target[hi-1]+1e-10))
        if len(ids)<2:continue
        # Uniform physical grid from the source timestamps, not a shifted clock.
        tu=t[ids[0]]+np.arange(len(ids))/hz
        flat=w[ids].reshape(len(ids),-1)
        uniform=np.column_stack([np.interp(tu,t[ids],flat[:,j]) for j in range(flat.shape[1])]).reshape(-1,2,6)
        a=resample_poly(uniform,ratio.numerator,ratio.denominator,axis=0,window=('kaiser',5.),padtype='reflect')
        ta=tu[0]+np.arange(len(a))/250
        dest=target[lo:hi]
        for foot in range(2):
            for k in range(6):out[lo:hi,foot,k]=np.interp(dest,ta,a[:,foot,k])
        edges[lo:min(hi,lo+10)]=True;edges[max(lo,hi-10):hi]=True
    return out,edges


@lru_cache(maxsize=1)
def quality_index():
    return {(r['actor_id'].split('/')[1],r['motion']):r['mask'] for r in read(OUT/'original_masks_audit.json')}


def apply_quality(o,reasons,names,times):
    """Prior original-observation flags remove evidence; never read repair products."""
    if not np.array_equal(o['times'],times):raise ValueError('original_quality_clock_identity')
    for i,n in enumerate(names):
        if n in o['names']:
            j=o['names'].index(n);bad=reasons[:,i]!=0
            o['points'][bad,j]=np.nan;o['valid'][bad,j]=False
