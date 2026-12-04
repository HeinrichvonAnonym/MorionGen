"""Display-only revision: every native VTP triangle, depth-sorted orthographic views.

Reads frozen numerical results. Does not calibrate, evaluate, or replace an
existing artifact. The original experiment's implementation stays byte-frozen.
"""
from pathlib import Path
import argparse
import io
import time
import numpy as np

from ..artifacts import asset,write_new
from ..core._io import read
from ..core.target_kinematics import NativeTarget,TargetFK
from .access import OUT,install_guard
from .anatomy import meshes,transform_meshes,neutral_coordinates,muscle_lines,vec


VIEWS={
    'front':np.array([[0,0,1],[0,1,0],[1,0,0.]]),
    'side':np.array([[1,0,0],[0,1,0],[0,0,1.]]),
    'back':np.array([[0,0,-1],[0,1,0],[-1,0,0.]]),
    'oblique':np.array([[.70710678,0,.70710678],[-.08617464,.99254615,.08617464],[.70183611,.12186934,-.70183611]])}


def draw(ax,native,geometry,q,view):
    from matplotlib.collections import PolyCollection,LineCollection
    clouds,T=transform_meshes(native,geometry,q)
    shift=T['pelvis'][:3,3].copy()
    shift[1]=min(v[:,1].min() for g,v in zip(geometry,clouds) if g['body'].startswith(('calcn','toes')))
    camera=VIEWS[view]
    triangles=np.concatenate([(v-shift)[g['faces']] for g,v in zip(geometry,clouds)])
    projected=triangles@camera.T
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-15)
    light=camera[2]+np.array([-.25,.8,.1]);light/=np.linalg.norm(light)
    illumination=.52+.48*np.abs(normals@light)
    colors=np.array([.82,.76,.64])[None]*illumination[:,None]
    order=np.argsort(projected[:,:,2].mean(1))
    ax.add_collection(PolyCollection(projected[order,:,:2],facecolors=colors[order],edgecolors='none',rasterized=True,zorder=2))
    lines=[((p-shift)@camera.T)[:,:2] for p in muscle_lines(native)]
    ax.add_collection(LineCollection(lines,colors='#a82e45',linewidths=.65,alpha=.55,zorder=3))
    com=(vec(native.model.calcMassCenterPosition(native.state))-shift)@camera.T
    back=(T['torso'][:3,3]-shift)@camera.T
    ax.scatter(*com[:2],c='#0085ad',s=28,zorder=5,label='whole COM')
    ax.scatter(*back[:2],c='#ee8c21',s=25,zorder=5,label='L5/S1')
    ax.set_xlim(-.58,.58);ax.set_ylim(-.03,2.16);ax.set_aspect('equal')
    ax.set_yticks(np.arange(0,2.16,.25));ax.grid(color='#e5e9ed',linewidth=.7,zorder=0)
    ax.axhline(0,color='#667784',linewidth=.7);ax.tick_params(labelsize=8)
    ax.set_xlabel('metres',fontsize=9);ax.spines[['top','right']].set_visible(False)


def neutral(dest,models,domain):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    native=[]
    for label,ref in models:
        fk,q=neutral_coordinates(ref,domain);native.append((label,NativeTarget(ref,fk.names),meshes(ref['path']),q))
    refs=[]
    for view in ('front','side','back'):
        fig,axs=plt.subplots(1,len(native),figsize=(3.8*len(native),7.8),facecolor='white')
        for ax,(label,n,g,q) in zip(np.atleast_1d(axs),native):draw(ax,n,g,q,view);ax.set_title(label,fontsize=12,pad=12)
        np.atleast_1d(axs)[0].set_ylabel('height above mesh sole (m)',fontsize=9)
        np.atleast_1d(axs)[-1].legend(loc='upper right',fontsize=8,frameon=False)
        fig.suptitle(f'{view.upper()} | every VTP triangle + native muscle paths | same physical scale',fontsize=11)
        fig.tight_layout(rect=(0,0,1,.96));path=dest/('neutral_'+view+'.png')
        if path.exists():raise FileExistsError(path)
        fig.savefig(path,dpi=160);plt.close(fig);refs.append(asset(path))
    return refs


def animation(dest,models,domain,oldq,newq,t):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    names=TargetFK(models[1][1],domain).names
    prepared=[(label,NativeTarget(ref,names),meshes(ref['path'])) for label,ref in models]
    frames=[];ids=np.unique(np.linspace(0,len(t)-1,24,dtype=int))
    for i in ids:
        fig,axs=plt.subplots(1,2,figsize=(7.3,6.7),facecolor='white')
        for ax,(label,n,g),q in zip(axs,prepared,(oldq,newq)):
            draw(ax,n,g,q[i],'oblique');ax.set_title(label,fontsize=11)
        fig.suptitle(f'Native motion / every mesh triangle | t={t[i]:.3f}s\n24-frame comparison preview; pelvis-horizontal and sole alignment per frame',fontsize=9)
        fig.tight_layout(rect=(0,0,1,.94));buf=io.BytesIO();fig.savefig(buf,format='png',dpi=105);plt.close(fig);buf.seek(0)
        frames.append(Image.open(buf).convert('RGB'))
    p=dest/'motion_comparison.gif'
    if p.exists():raise FileExistsError(p)
    frames[0].save(p,save_all=True,append_images=frames[1:],duration=150,loop=0)
    return asset(p)


def main(run):
    from .sandbox import install_write_sandbox
    sandbox=install_write_sandbox(OUT)
    guard=install_guard(run/'logs'/('python_full_render_'+str(time.time_ns())+'.jsonl'))
    reg=read(asset(run/'registration.json'));summary=read(asset(run/'gate1_summary.json'))
    report=(run/'gate1_report.html').read_text();replacements={};artifacts=[]
    for row in summary['actors']:
        actor=row['actor_id'];folder=run/actor.replace('/','__');dest=folder/'full_mesh_render_v2';dest.mkdir(exist_ok=False)
        original=next(a for a in reg['actors'] if a['actor_id']==actor);source_reg=read(original['registration']);domain=read(source_reg['model_contract'])
        models=[('Template',asset(folder/'target/registered_base.osim')),('Old Protocol D',original['old_model'])]
        if row['status']=='EVALUATED':models.append(('Protocol D v2',row['anatomy']['new']['model']))
        refs=neutral(dest,models,domain)
        for old,new in zip(row['views'],refs):replacements[str(Path(old['path']).relative_to(run))]=str(Path(new['path']).relative_to(run))
        row['views']=refs;artifacts.extend(refs)
        for i,comparison in enumerate(row.get('K_comparisons',[])):
            if not comparison.get('animation'):continue
            old=read(original['old_freeze'])['model'];new=row['anatomy']['new']['model']
            with np.load(comparison['old_K']['arrays']['path'],allow_pickle=False) as z:oldq=z['q'];t=z['time']
            with np.load(comparison['new_K']['arrays']['path'],allow_pickle=False) as z:newq=z['q']
            animation_dir=dest/f'validation_{i:03d}';animation_dir.mkdir()
            ref=animation(animation_dir,[('Old Protocol D',old),('Protocol D v2',new)],domain,oldq,newq,t)
            replacements[str(Path(comparison['animation']['path']).relative_to(run))]=str(Path(ref['path']).relative_to(run))
            comparison['animation']=ref;artifacts.append(ref)
        print(actor,'full mesh render complete',flush=True)
    for before,after in replacements.items():report=report.replace(before,after)
    report=report.replace('gate1_summary.json','gate1_summary_full_v2.json')
    report=report.replace('artifact_manifest.json','display_manifest_v2.json')
    report=report.replace('<h2>访问与复现</h2>','<h2>访问与复现</h2><p class="fail">输出隔离审计 FAIL：首版渲染的原生 fontconfig 创建了任务目录外的字体缓存（Anaconda fontconfig cache）。未发现禁区数据访问。违规记录保留；后续完整网格渲染启用 Linux Landlock 内核写入边界，并显式指定任务内字体缓存。</p>')
    summary['display_revision']=dict(all_mesh_triangles=True,models_and_trajectories_changed=False,original=asset(run/'gate1_summary.json'))
    summary['display_revision']['write_sandbox']=sandbox
    ref=write_new(run/'gate1_summary_full_v2.json',summary);artifacts.append(ref)
    with (run/'gate1_report_full_v2.html').open('x') as h:h.write(report)
    artifacts.append(asset(run/'gate1_report_full_v2.html'))
    write_new(run/'display_manifest_v2.json',dict(schema='protocol-d-v2-full-mesh-display',implementation=asset(__file__),
        scientific_manifest=asset(run/'artifact_manifest.json'),artifacts=artifacts,scientific_results_changed=False,write_sandbox=sandbox))
    if guard['denied']:raise PermissionError('unexpected_access_denial')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=Path(a.run)
    if not run.is_relative_to(OUT):raise PermissionError('task_output_only')
    main(run)
