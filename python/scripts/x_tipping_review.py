"""Self-contained offline perspective 3D reviewer, no network or libraries."""
import json
import numpy as np
from x_tipping_access import *
from x_tipping_injection import CASES
from motiogen.evalkit.alignment.core.s8_core2a_math import wrench_components
from motiogen.evalkit.alignment.core.s8_core2a_propagation import resample

def finite_json(value):
    if isinstance(value,np.ndarray):return finite_json(value.tolist())
    if isinstance(value,dict):return {k:finite_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [finite_json(v) for v in value]
    if isinstance(value,(float,np.floating)):return round(float(value),6) if np.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    return value

def render(data):
    encoded=json.dumps(finite_json(data),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    return TEMPLATE.replace('__PAYLOAD__',encoded)

TEMPLATE='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>X-Tip · 冻结 J 物理缺陷复核</title>
<style>body{margin:0;background:#101a25;color:#e2eaf1;font:14px system-ui}header,aside{padding:16px 24px}h1{font-size:21px;margin:0 0 8px}p{margin:6px 0;color:#aabac8}select,button{background:#24384b;color:white;border:1px solid #587086;border-radius:6px;padding:7px;margin:3px}label{margin-right:16px}#view{display:block;width:100%;height:530px;background:#152333}#curves{width:100%;height:190px;display:block}input{vertical-align:middle}#frame{width:60%}#stats{font:14px ui-monospace;line-height:1.8;color:#fbce8c}#notice{color:#ffbd88}footer{padding:16px 24px;color:#9dabb8}</style>
<header><h1>X-Tip / 贴地倾倒与时间压缩</h1><p>原生 OpenSim FK · 冻结 J · Y-up · 同坐标系叠加 · 单文件离线复核</p>
<select id="actor"></select><select id="window"></select><select id="case"></select>
<label><input type="checkbox" id="overlay" checked>干净动作叠加</label><button id="play">播放</button>
<p><label>水平旋转 <input id="yaw" type="range" min="-180" max="180" value="-40"></label><label>俯仰 <input id="pitch" type="range" min="5" max="80" value="20"></label></p></header>
<canvas id="view"></canvas><aside><input id="frame" type="range" min="0" max="1" value="0"><span id="clock"></span><div id="stats"></div><div id="notice"></div></aside><canvas id="curves"></canvas>
<footer>灰蓝：原动作；橙红：注入；青／紫：左右脚 J 预测 GRF。脚底轮廓绘为地面投影；绿色合并凸包只含活跃接触脚。箭头长度为 F/BW × 0.6 m。COM 越界是几何描述，不能单独证明动态动作必然倾倒。缺失帧和无载脚 COP 显示为“未评分／无定义”，绝不补零。曲线对应匹配 10 Hz 需求，输出不滤波。穿地几何属于 K 层，未混入 6D 物理残余。</footer>
<script id="payload" type="application/json">__PAYLOAD__</script><script>
'use strict';const DATA=JSON.parse(document.getElementById('payload').textContent),$=id=>document.getElementById(id);
const edges=[[0,1],[1,2],[2,3],[3,4],[4,5],[0,6],[6,7],[7,8],[8,9],[9,10],[0,11],[11,18],[18,19],[18,12],[12,13],[13,14],[18,15],[15,16],[16,17]];
let row,clip,clean,playing=false,last=null,carry=0;const cv=$('view'),cx=cv.getContext('2d'),cc=$('curves'),ct=cc.getContext('2d');
function options(id,rows){$(id).replaceChildren(...rows.map(([v,t])=>Object.assign(document.createElement('option'),{value:v,textContent:t})));}
options('actor',[...new Set(DATA.map(x=>x.actor))].map(x=>[x,x]));
function actor(){options('window',DATA.map((x,i)=>[i,x]).filter(([i,x])=>x.actor==$('actor').value).map(([i,x])=>[i,x.window+' · '+x.family+' · '+x.label]));windowChange();}
function windowChange(){row=DATA[+$('window').value];options('case',Object.entries(row.clips).map(([k,v])=>[k,v.title]));caseChange();}
function caseChange(){clip=row.clips[$('case').value];clean=row.clips.control;$('frame').max=clip.time.length-1;const first=clip.eligible.findIndex((v,i)=>v&&clip.f[i]!==null&&clip.m[i]!==null);$('frame').value=Math.max(0,first);last=null;carry=0;draw();}
function resize(c){const r=c.getBoundingClientRect();c.width=r.width*devicePixelRatio;c.height=r.height*devicePixelRatio;const z=c.getContext('2d');z.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);return [r.width,r.height];}
function hull(p){p=p.map(v=>[v[0],v[2]]).sort((a,b)=>a[0]-b[0]||a[1]-b[1]);const cross=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);let a=[],b=[];for(const v of p){while(a.length>1&&cross(a.at(-2),a.at(-1),v)<=0)a.pop();a.push(v);}for(const v of [...p].reverse()){while(b.length>1&&cross(b.at(-2),b.at(-1),v)<=0)b.pop();b.push(v);}return a.slice(0,-1).concat(b.slice(0,-1)).map(v=>[v[0],0,v[1]]);}
function draw(){if(!clip)return;const i=+$('frame').value,[W,H]=resize(cv);cx.clearRect(0,0,W,H);const center=row.view_center,rad=row.view_radius,distance=Math.max(4,3*rad),ya=+$('yaw').value*Math.PI/180,pi=+$('pitch').value*Math.PI/180;
const project=p=>{const x=p[0]-center[0],y=p[1]-center[1],z=p[2]-center[2],u=Math.cos(ya)*x+Math.sin(ya)*z,d=-Math.sin(ya)*x+Math.cos(ya)*z,v=Math.cos(pi)*y-Math.sin(pi)*d,depth=Math.sin(pi)*y+Math.cos(pi)*d,scale=Math.min(W,H)*.44/rad*distance/(distance+depth);return [W/2+u*scale,H/2-v*scale];};
function line(a,b,color,width=1){if(!a||!b||a.some(x=>x===null)||b.some(x=>x===null))return;const p=project(a),q=project(b);cx.beginPath();cx.moveTo(...p);cx.lineTo(...q);cx.strokeStyle=color;cx.lineWidth=width;cx.stroke();}
function dot(p,color,r=5){if(!p||p.some(x=>x===null))return;cx.beginPath();cx.arc(...project(p),r,0,7);cx.fillStyle=color;cx.fill();}
function polygon(p,color){if(!p||p.some(v=>v.some(x=>x===null)))return;const h=hull(p);for(let j=0;j<h.length;j++)line(h[j],h[(j+1)%h.length],color,2);}
for(let k=-10;k<=10;k++){let d=k*.2;line([center[0]-2,0,center[2]+d],[center[0]+2,0,center[2]+d],'#263c4b');line([center[0]+d,0,center[2]-2],[center[0]+d,0,center[2]+2],'#263c4b');}
const j=Math.round(i/(clip.time.length-1)*(clean.time.length-1));function body(b,color){if(!b)return;for(const [a,c] of edges)line(b[a],b[c],color,4);for(const p of b)dot(p,color,3);dot(b[19],color,10);}
if($('overlay').checked)body($('case').value.startsWith('compression')?clip.skeleton[i]:clean.skeleton[j],'#7893a377');body(clip.skeleton[i],'#eb7957');
let points=[];for(let f=0;f<2;f++){polygon(clip.polygons[i][f],f?'#d6a2e3':'#82cddd');if(clip.active[i][f])points.push(...clip.polygons[i][f]);}if(points.length)polygon(points,'#65d49b');
const com=clip.COM[i],out=clip.outside[i];if(com&&com[0]!==null){const down=[com[0],0,com[2]],col=out===null?'#94a3b8':out>0?'#ff5f65':'#65d49b';dot(com,'#ffdc83',7);dot(down,col,6);line(com,down,col);const p=project(down);cx.fillStyle=col;cx.fillText(out===null?'无支撑':(out*100).toFixed(2)+' cm',p[0]+9,p[1]-8);}
for(let f=0;f<2;f++){const p=clip.cop[i][f],v=clip.force[i][f];if(!p||p[0]===null||!v||v[0]===null)continue;const end=p.map((x,k)=>x+v[k]/row.bw*.6),c=f?'#cc95ee':'#6de2dc';line(p,end,c,3);dot(p,c,4);const a=project(p),b=project(end),ang=Math.atan2(b[1]-a[1],b[0]-a[0]);cx.beginPath();cx.moveTo(...b);cx.lineTo(b[0]-10*Math.cos(ang-.4),b[1]-10*Math.sin(ang-.4));cx.lineTo(b[0]-10*Math.cos(ang+.4),b[1]-10*Math.sin(ang+.4));cx.closePath();cx.fillStyle=c;cx.fill();}
const scored=clip.eligible[i]&&clip.f[i]!==null&&clip.m[i]!==null,fmt=(x,n=4)=>x===null?'未评分':x.toFixed(n);$('clock').textContent='  '+fmt(clip.time[i]-clip.time[0],3)+' s · '+(i+1)+'/'+clip.time.length;
$('stats').textContent='tilt='+fmt(clip.tilt[i],2)+'°  foot_drift='+fmt(clip.drift[i]===null?null:clip.drift[i]*1000,6)+' mm  COM outside='+fmt(out===null?null:out*100,2)+' cm  |  F='+fmt(clip.f[i])+' BW  M_COM='+fmt(clip.m[i])+' BW·H  |  约束违规='+(scored?clip.constraints:'未评分');
$('notice').textContent=clip.note+(scored?'':' · 此帧未纳入评分（源缺口／导数边缘／观测不足／预测缺失）');
const [cw,ch]=resize(cc);ct.clearRect(0,0,cw,ch);for(let k=0;k<2;k++){const vals=k?clip.curve_m:clip.curve_f,col=k?'#c296ff':'#ffd182',top=25,bottom=ch-25,left=50+k*cw/2,right=(k+1)*cw/2-20,max=Math.max(.01,...vals.filter(v=>v!==null));ct.strokeStyle='#425b6f';ct.strokeRect(left,top,right-left,bottom-top);ct.fillStyle=col;ct.fillText(k?'COM 力矩残余 (BW·H)':'3D 合力残余 (BW)',left,16);ct.fillText(max.toFixed(3),left-43,top+5);ct.beginPath();let open=false;vals.forEach((v,j)=>{if(v===null){open=false;return;}const x=left+j/(vals.length-1)*(right-left),y=bottom-v/max*(bottom-top);if(open)ct.lineTo(x,y);else ct.moveTo(x,y);open=true;});ct.strokeStyle=col;ct.stroke();const x=left+(clip.time[i]-clip.curve_time[0])/(clip.curve_time.at(-1)-clip.curve_time[0])*(right-left);ct.beginPath();ct.moveTo(x,top);ct.lineTo(x,bottom);ct.strokeStyle='#ecf0f6';ct.stroke();}}
$('actor').onchange=actor;$('window').onchange=windowChange;$('case').onchange=caseChange;for(const id of ['overlay','yaw','pitch','frame'])$(id).oninput=draw;
$('play').onclick=()=>{playing=!playing;last=null;carry=0;$('play').textContent=playing?'暂停':'播放';};function tick(t){if(playing&&clip){if(last!==null){carry+=Math.max(0,t-last);const interval=Math.max(4,(clip.time[1]-clip.time[0])*1000),steps=Math.floor((carry+1e-7)/interval);if(steps){$('frame').value=(+$('frame').value+steps)%clip.time.length;carry-=steps*interval;draw();}}last=t;}requestAnimationFrame(tick);}window.onresize=draw;actor();requestAnimationFrame(tick);
</script></html>'''

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--preview',action='store_true');parser.add_argument('--preview-revision',type=int,default=0);args=parser.parse_args()
    if not 0<=args.preview_revision<=100 or (args.preview_revision and not args.preview):raise ValueError('preview_revision')
    reg=read(OUT/'registration.json');data=[]
    for route in reg['routes']:
        if route['label']!='R_K' and not (route['family']=='low_dynamic' and route['label'] in ('ardy','motionlcm')):continue
        require_actor(route['actor_id']);dest=OUT/'final_runs'/route['window_id']/route['label'];clips={}
        if args.preview and args.preview_revision and not (dest/'complete.json').exists():continue
        if not (dest/'control.json').exists():continue
        control=arrays(route['actor_id'],read(dest/'control.json')['arrays'])
        common=control['eligible']&np.isfinite(control['J_force'])&np.isfinite(control['L_force'])
        for name,kind,value in CASES:
            p=dest/(name+'.json')
            if not p.exists():continue
            r=read(p);z=arrays(route['actor_id'],r['arrays']);step=max(1,int(np.ceil(len(z['time'])/125)));ids=np.arange(0,len(z['time']),step)
            support=resample(control['time'],control['active'].sum(1).astype(float),common,np.zeros(len(common),bool),z['phase_time'])
            score_mask=z['eligible']&np.isfinite(z['J_force'])&np.isfinite(z['L_force'])&np.isfinite(support)
            if kind.startswith('ankle'):score_mask&=support==2
            f,cop,_=wrench_components(z['J_wrench']);skeleton=z['skeleton'][ids]
            title=name.replace('ankle_forward','A 踝枢轴前倾').replace('ankle_lateral','A 踝枢轴侧倾').replace('lumbar_forward','B 腰椎前倾').replace('lumbar_lateral','B 腰椎侧倾').replace('compression','C 时间压缩').replace('control','原动作')
            clips[name]=dict(title=title,time=z['time'][ids],skeleton=skeleton,polygons=z['polygons'][ids],active=z['active'][ids],COM=z['COM'][ids],outside=z['outside'][ids],force=f[ids],cop=cop[ids],f=z['J_force'][ids],m=z['J_moment_com'][ids],drift=z['foot_drift'][ids],eligible=score_mask[ids],tilt=z['tilt'][ids],constraints='0.0000' if r['constraints']['J']['numerical_zero_at_1e_9'] else '见完整审计',note='请求 '+str(value)+'；'+('达到目标' if r['geometry']['target_reached'] else str(r['geometry']['reason']))+('；A 只在原动作双支撑帧评分' if kind.startswith('ankle') else ''),center=np.nanmedian(z['skeleton'][:,0],axis=0))
            clips[name].update(curve_time=z['time'],curve_f=z['J_force'],curve_m=z['J_moment_com'])
        if 'control' in clips:
            # One enclosing sphere for every case in this window preserves
            # overlay scale and keeps the full skeleton visible at any yaw.
            points=np.concatenate([c[k].reshape(-1,3) for c in clips.values() for k in ('skeleton','polygons','COM')])
            points=points[np.isfinite(points).all(1)]
            lo=points.min(0);hi=points.max(0);lo[1]=min(0.,lo[1]);center=(lo+hi)/2
            # The box also includes y=0, so projected COM/footprints fit too.
            radius=max(.8,float(np.linalg.norm((hi-lo)/2)))
            data.append(dict(actor=route['actor_id'],window=route['window_id'],label=route['label'],family=route['family'],bw=ANTHRO[route['actor_id']][0]*9.80665,clips=clips,view_center=center,view_radius=radius))
    suffix=('_r'+str(args.preview_revision)) if args.preview_revision else ''
    path=OUT/('tipping_preview3d'+suffix+'.html' if args.preview else 'tipping_review3d.html')
    if path.exists():raise ValueError('no_review_overwrite')
    path.write_text(render(data));write(OUT/('preview_receipt'+suffix+'.json' if args.preview else 'review_receipt.json'),dict(html=asset(path),windows=len(data),unique_source_windows=len({r['window'] for r in data}),actors=sorted({r['actor'] for r in data}),channels={label:sum(r['label']==label for r in data) for label in sorted({r['label'] for r in data})},clips=sum(len(r['clips']) for r in data),external_resources=0,frames_per_clip_at_most=125,curve_grid_hz=250,full_curve_samples=True))
    print(path,flush=True)

if __name__=='__main__':main()
