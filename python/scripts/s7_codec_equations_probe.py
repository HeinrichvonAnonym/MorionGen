"""Execute the installed publisher's two encoder equations with NumPy primitives.

No torch environment is invoked. This verifies equations in float64, separately
from existing frozen float32 SDK decode evidence. No publisher data is opened.
"""
import ast
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from types import SimpleNamespace
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.s7_formats import arrays,Y_TO_Z
from motiogen.evalkit.alignment.s7_humanml_codec import encode,CHAINS,AXES

SDK=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/baselines/OmniControl/data_loaders/humanml')
ROOT=Path(__file__).resolve().parents[2]

def qinv(q):return np.asarray(q)*[1,-1,-1,-1]
def qmul(q,r):
    w,x,y,z=np.moveaxis(q,-1,0);a,b,c,d=np.moveaxis(r,-1,0)
    return np.stack([w*a-x*b-y*c-z*d,w*b+x*a+y*d-z*c,w*c-x*d+y*a+z*b,w*d+x*c-y*b+z*a],-1)
def qrot(q,v):
    cross=np.cross(q[...,1:],v)
    return v+2*(q[...,:1]*cross+np.cross(q[...,1:],cross))
def qbetween(a,b):
    w=np.sqrt(np.sum(a*a,axis=-1)*np.sum(b*b,axis=-1))+np.sum(a*b,axis=-1)
    q=np.concatenate([w[...,None],np.cross(a,b)],-1)
    return q/np.linalg.norm(q,axis=-1,keepdims=True)
def six(q):
    # Independent basis-vector quaternion products, rather than SciPy matrices.
    cols=[qrot(q,np.broadcast_to(v,q.shape[:-1]+(3,))) for v in np.eye(3)[:2]]
    return np.concatenate(cols,-1)
def extract(function,path,scope):
    tree=ast.parse(path.read_text());node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==function)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),scope)
    return scope[function]
def reference_encoder():
    scope=dict(np=np,filters=SimpleNamespace(gaussian_filter1d=gaussian_filter1d),qbetween_np=qbetween,qmul_np=qmul,
        qinv_np=qinv,qrot_np=qrot,quaternion_to_cont6d_np=six)
    ik=extract('inverse_kinematics_np',SDK/'common/skeleton.py',scope)
    class Skeleton:
        def __init__(self,offsets,chains,device):self._raw_offset_np=offsets;self._kinematic_tree=chains
        inverse_kinematics_np=ik
    scope['Skeleton']=Skeleton
    # Publisher source uses removed np.float only for two contact casts.
    proxy=SimpleNamespace(**{name:getattr(np,name) for name in dir(np)});proxy.float=float;scope['np']=proxy
    return extract('extract_features',SDK/'scripts/motion_process.py',scope)

def main(rig=False):
    out=Path(read(asset(ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v1.json'))['output_root']);index=read(asset(out/('rig_correction/conversion_acceptance.json' if rig else 'conversion_acceptance_v2.json')))
    encoder=reference_encoder();rows=[]
    for ref in index['records']:
        r=read(ref)
        if r['method']!='omnicontrol' or r['historical_exact_input']:continue
        if rig:r=next(read(x) for x in index['records'] if read(x)['window_id']==r['window_id'] and read(x)['method']=='motionlcm')
        p=arrays(next(x for x in r['native_inputs'] if x['path'].endswith('/motion.npz')))['joints']@Y_TO_Z
        expected=encoder(p.copy(),.002,AXES,CHAINS,[2,1,17,16],[8,11],[7,10]);got=encode(p)
        error=float(abs(expected-got).max());assert error<=1e-10,(r['route'],error)
        rows.append(dict(route=r['route'],encoder_equations_max_abs=error))
    write_new(out/('rig_correction' if rig else 'format_completion')/'publisher_equations_probe.json',dict(passed=True,routes=rows,
        source=[asset(SDK/'scripts/motion_process.py'),asset(SDK/'common/skeleton.py'),asset(SDK/'common/quaternion.py')],
        scope='Original encoder function bodies; independent float64 NumPy quaternion primitives; not a new torch SDK execution',no_packages_installed=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rig',action='store_true');main(p.parse_args().rig)
