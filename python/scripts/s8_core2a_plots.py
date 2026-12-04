"""Deterministic plan-view geometry/COP examples, no error-based selection."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from motiogen.evalkit.alignment.s8_core2a_access import *
from motiogen.evalkit.alignment.core.s8_core2a_math import wrench_components
from s8_core2a_predict import key


if __name__=='__main__':
    install_guard();reg=read(OUT/'registration.json');cv=read(OUT/'cross_validation.json')
    selected=set(read(OUT/'execution_plan.json')['prediction_motions']);candidate=key(cv['recommended_family'],cv['final_development_weight'])
    dest=OUT/'figures';dest.mkdir(exist_ok=True);receipts=[]
    for actor in ACTORS:
        require_actor(actor);fig,axes=plt.subplots(1,5,figsize=(19,4.5),constrained_layout=True);examples=[]
        for ax,family in zip(axes,('static','walk','squat','jump','other')):
            rows=sorted([r for r in reg['records'] if r['actor_id']==actor and r['family']==family and r['motion_id'] in selected],key=lambda r:r['motion_id'])
            if not rows:ax.set_title(family+' unavailable');continue
            row=rows[0];base=OUT/actor.replace('/','__');native=read(base/'native'/row['motion_id']/'result.json');pred=read(base/'prediction'/row['motion_id']/'result.json')
            with np.load(native['arrays']['path'],allow_pickle=False) as a:
                ids=np.flatnonzero(a['eligible']);i=int(ids[len(ids)//2]);poly=a['polygons'][i];gold=a['gold_raw'][i];time=float(a['time'][i])
            with np.load(pred['arrays']['path'],allow_pickle=False) as a:w=a[candidate+'_raw'][i]
            for foot in range(2):
                points=poly[foot][:,[0,2]];h=ConvexHull(points).vertices;loop=points[np.r_[h,h[0]]]
                ax.plot(loop[:,0],loop[:,1],color='0.35',linewidth=1.5);ax.text(*points.mean(0),('L','R')[foot],color='0.3')
            bw=ANTHRO[actor][0]*9.80665
            for value,color,name in ((gold,'#c64a27','gold'),(w,'#2768ba','prediction')):
                force,cop,_=wrench_components(value)
                for f in range(2):
                    if not np.isfinite(cop[f]).all():continue
                    x,z=cop[f,[0,2]];ax.scatter(x,z,c=color,s=34,marker='x' if name=='gold' else 'o',label=name if f==0 else None)
                    ax.arrow(x,z,force[f,0]/bw*.2,force[f,2]/bw*.2,color=color,width=.0005,length_includes_head=True)
            ax.set_title(family+' / t='+format(time,'.3f')+' s\nFy/BW gold '+str(np.round(gold[:,1]/bw,2))+'\npred '+str(np.round(w[:,1]/bw,2)),fontsize=9)
            ax.set_xlabel('ground X (m)');ax.set_ylabel('ground Z (m)');ax.set_aspect('equal',adjustable='datalim');ax.margins(.18);ax.grid(alpha=.2)
            examples.append(dict(motion_id=row['motion_id'],family=family,source_frame=i,time_s=time))
        axes[0].legend(loc='best',fontsize=8)
        fig.suptitle(actor+' | '+candidate+' | raw COP and horizontal force (0.2 m per BW); first lexical trial, middle eligible frame',fontsize=11)
        path=dest/(actor.replace('/','__')+'_geometry_cop.png');fig.savefig(path,dpi=150);plt.close(fig)
        receipts.append(dict(actor_id=actor,figure=asset(path),examples=examples))
    write(OUT/'visual_review.json',dict(selection='source identity then middle eligible frame, no error-based selection',records=receipts,formal_user_signoff=False))
    print('Four deterministic optical/COP review sheets',flush=True)
