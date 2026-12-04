"""Source-anchored 3D review sheets; reuse the fixed plan-view sample identities."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from motiogen.evalkit.alignment.s8_core2a_access import *
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from motiogen.evalkit.alignment.core.s8_core2a_math import wrench_components
from s8_core2a_predict import key


def lab(x):return np.asarray(x)[...,[0,2,1]]*np.array([1.,-1.,1.])


if __name__=='__main__':
    install_guard();reg=read(OUT/'registration.json');cv=read(OUT/'cross_validation.json');receipts=[]
    name=key(cv['recommended_family'],cv['final_development_weight'])
    for selection in read(OUT/'visual_review.json')['records']:
        actor=selection['actor_id'];require_actor(actor);base=OUT/actor.replace('/','__')
        model=next(m for m in reg['models'] if m['actor_id']==actor);detail=read(model['receipt'])
        e=NativeDemand(model['model']['path'],detail['coordinate_names'])
        fig=plt.figure(figsize=(22,5.5),constrained_layout=True)
        for k,example in enumerate(selection['examples']):
            row=next(r for r in reg['records'] if r['motion_id']==example['motion_id']);i=example['source_frame']
            n=read(base/'native'/row['motion_id']/'result.json');p=read(base/'prediction'/row['motion_id']/'result.json')
            with np.load(row['states']['path'],allow_pickle=False) as a:q=a['q'][i]
            with np.load(row['arrays']['path'],allow_pickle=False) as a:points=a['points'][i]
            with np.load(n['arrays']['path'],allow_pickle=False) as a:poly=a['polygons'][i];gold=a['gold_raw'][i]
            with np.load(p['arrays']['path'],allow_pickle=False) as a:pred=a[name+'_raw'][i]
            e.state_at(q);orig={name:lab(e.vec3(b.getTransformInGround(e.state).p())) for name,b in e.bodies.items()}
            ax=fig.add_subplot(1,5,k+1,projection='3d');xyz=lab(points);good=np.isfinite(xyz).all(1)
            ax.scatter(*xyz[good].T,s=5,color='0.6',alpha=.6,label='source optical')
            for j in e.joints:
                a=j.getParentFrame().findBaseFrame().getName();b=j.getChildFrame().findBaseFrame().getName()
                line=np.stack((orig[a],orig[b]));ax.plot(*line.T,color='#27806b',linewidth=1.6)
            for foot in range(2):
                hull=ConvexHull(poly[foot][:,[0,2]]).vertices;v=poly[foot][np.r_[hull,hull[0]]].copy();v[:,1]=0
                ax.plot(*lab(v).T,color='0.3',linewidth=1.5)
            for wrench,color,label in ((gold,'#c64a27','gold'),(pred,'#2768ba','prediction')):
                force,cop,_=wrench_components(wrench)
                for foot in range(2):
                    if not np.isfinite(cop[foot]).all():continue
                    pos=lab(cop[foot]);v=lab(force[foot])/(ANTHRO[actor][0]*9.80665)
                    ax.quiver(*pos,*v,color=color,arrow_length_ratio=.08,linewidth=1.6,label=label if foot==0 else None)
            center=np.nanmean(xyz[good,:2],axis=0);ax.set_xlim(center[0]-.65,center[0]+.65);ax.set_ylim(center[1]-.65,center[1]+.65)
            ax.set_zlim(0,max(1.9,float(xyz[good,2].max())+.1));ax.set_box_aspect((1.3,1.3,2.))
            ax.view_init(elev=18,azim=-60);ax.set_xlabel('lab X (m)');ax.set_ylabel('lab Y (m)');ax.set_zlabel('lab Z (m)')
            ax.set_title(example['family']+' / '+format(example['time_s'],'.3f')+' s',fontsize=10)
            if k==0:ax.legend(fontsize=7,loc='upper left')
        fig.suptitle(actor+' | independent optical markers + native body-origin links (not bone surfaces) | ground force arrows: 1 m per BW',fontsize=11)
        path=OUT/'figures'/(actor.replace('/','__')+'_source_model_force_3d_v2.png');fig.savefig(path,dpi=150,bbox_inches='tight',pad_inches=.2);plt.close(fig)
        receipts.append(dict(actor_id=actor,figure=asset(path),examples=selection['examples']))
    previous=OUT/'visual_review_3d.json'
    write(OUT/'visual_review_3d_v2.json',dict(records=receipts,selection_receipt=asset(OUT/'visual_review.json'),
        earlier_layout=asset(previous) if previous.exists() else None,layout_change='extra margins and tight export to preserve axis labels; same sample identities and data',
        user_review_pending=True,numerical_failures_cannot_be_overridden=True))
    print('Four 3D source/model/force review sheets',flush=True)
