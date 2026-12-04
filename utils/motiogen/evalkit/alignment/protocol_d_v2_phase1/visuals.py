"""Same-scale twenty-actor full-VTP contact sheets; no generative imagery."""
import numpy as np
from . import read,asset,write_new
from .models import context
from ..protocol_d_v2.render_full import draw
from ..protocol_d_v2.anatomy import neutral_coordinates,meshes
from ..core.target_kinematics import NativeTarget


def walls(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    reg=read(asset(run/'registration.json'));dest=run/'visual_wall';dest.mkdir(exist_ok=False)
    prepared=[]
    for row in reg['actors']:
        actor=row['actor_id'];_,_,ad=context(run,actor)
        cal=read(asset(ad/'calibration_result.json'));frozen=read(cal['freeze'])
        domain=read(read(row['registration'])['model_contract']);fk,q=neutral_coordinates(frozen['model'],domain)
        anatomy=read(read(asset(ad/'model_audit_result.json'))['anatomy'])
        prepared.append((actor,NativeTarget(frozen['model'],fk.names),meshes(frozen['model']['path']),q,anatomy))
    refs=[]
    for view in ('front','side','back'):
        fig,axs=plt.subplots(4,5,figsize=(15,22),facecolor='white')
        for ax,(actor,native,geometry,q,a) in zip(axs.flat,prepared):
            draw(ax,native,geometry,q,view)
            h=a['height_acceptance'];suffix=f"height {h['signed_relative_error']*100:+.2f}% {h['status']}" if h['true_m'] is not None else 'height truth not provided'
            ax.set_title(actor+'\n'+suffix,fontsize=8,color='#a32230' if h['status']=='FAIL' else '#17232d')
            ax.set_xlabel('m',fontsize=7)
        fig.suptitle('Protocol D v2 r3 | 20 Dev | '+view+'\nEvery VTP triangle + native muscle paths; common metre scale; mesh soles aligned',fontsize=12)
        fig.tight_layout(rect=(0,0,1,.97));path=dest/(view+'.png');fig.savefig(path,dpi=160);plt.close(fig);refs.append(asset(path))
    write_new(dest/'manifest.json',dict(actors=20,views=refs,full_VTP_triangles=True,scale_identical=True,geometry_changed=False))
    print('TWENTY_ACTOR_WALL_COMPLETE',flush=True)
