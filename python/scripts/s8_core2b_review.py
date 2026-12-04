"""Offline deterministic 3D wrench review; no parameter controls or new scores."""
import json
import numpy as np
from motiogen.evalkit.alignment.s8_core2b_access import *
from motiogen.evalkit.alignment.core.s8_core2a_math import wrench_components


def clean(v):
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,list):return [clean(x) for x in v]
    if isinstance(v,float) and not np.isfinite(v):return None
    return v


def main():
    reg=read(OUT/'registration.json');examples=[]
    for condition,subject in zip(('walking','walkingTS','squats','squatsAsym','STS','STSweakLegs','DJ'),(3,4,5,9,10,11,3)):
        row=sorted([r for r in reg['records'] if r['condition']==condition and r['subject']=='subject'+str(subject)],key=lambda r:r['motion'])[0]
        dest=OUT/row['subject']/row['motion'];nr=read(dest/'native.json');pr=read(dest/'prediction.json');verify(nr['arrays']);verify(pr['arrays'])
        with np.load(nr['arrays']['path']) as z,np.load(pr['arrays']['path']) as p:
            ids=np.arange(0,len(z['time']),4);w={k:p[k] for k in p.files};w['gold']=z['gold_lp10'];forces={}
            for k,a in w.items():
                f,cop,_=wrench_components(a);forces[k]=dict(force=clean(f[ids]/(nr['mass']*9.80665)),cop=clean(cop[ids]))
            examples.append(dict(name=row['subject']+'/'+row['motion'],condition=condition,time=clean(z['time'][ids]),polygons=clean(z['polygons'][ids]),COM=clean(z['COM'][ids]),eligible=z['eligible'][ids].tolist(),states=clean(z['contact_code'][ids]),forces=forces))
    html='''<!doctype html><meta charset="utf-8"><title>X4.2 来源与外力复核</title><style>body{font:16px system-ui;margin:24px;color:#19334b;background:#f5f8fa}canvas{background:white;border:1px solid #bdd0dc}select,input{margin:10px}small{display:block;max-width:960px}</style><h2>X4.2：来源与冻结预测外力复核</h2><p>黑色：实测；蓝色：预测。足部三点轮廓只作代理。七例按条件与受试者预定轮换取字典序首条，不改变评分面板。</p><select id="trial"></select><select id="method"></select><br><label>时刻<input id="frame" type="range" min="0" value="0"></label><label>视角<input id="angle" type="range" min="0" max="628" value="65"></label><div id="status"></div><canvas id="view" width="1000" height="620"></canvas><small>Y向上。箭头长度0.6米/1BW，仅为可视化比例。灰色点为原生模型质心；三角轮廓投影到Y=0。unknown或未评分段不补零；COP缺失时箭头借轮廓中心显示并明确标注。无模型调整、无自动播放、无参数调优。</small><script>const DATA=__DATA__;
const tr=document.getElementById('trial'),me=document.getElementById('method'),fr=document.getElementById('frame'),an=document.getElementById('angle'),cv=document.getElementById('view'),ctx=cv.getContext('2d');
DATA.forEach((r,i)=>tr.add(new Option(r.condition+' · '+r.name,i)));Object.keys(DATA[0].forces).filter(k=>k!=='gold').forEach(k=>me.add(new Option(k,k)));
function draw(){let r=DATA[+tr.value],i=+fr.value;fr.max=r.time.length-1;i=Math.min(i,+fr.max);let poly=r.polygons[i],center=[0,0,0],cnt=0;poly.flat().forEach(p=>{if(p.every(x=>x!==null)){center[0]+=p[0];center[2]+=p[2];cnt++}});if(cnt){center[0]/=cnt;center[2]/=cnt}let a=+an.value/100;
function project(p){let x=p[0]-center[0],z=p[2]-center[2],u=x*Math.cos(a)-z*Math.sin(a),d=x*Math.sin(a)+z*Math.cos(a);return[500+u*330,480-p[1]*330+d*100]}
function line(a,b,color,width=2){a=project(a);b=project(b);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke()}
ctx.clearRect(0,0,1000,620);for(let j=-5;j<=5;j++){let v=j*.2;line([center[0]-1,0,center[2]+v],[center[0]+1,0,center[2]+v],'#e8edf2',1);line([center[0]+v,0,center[2]-1],[center[0]+v,0,center[2]+1],'#e8edf2',1)}
poly.forEach((ps,f)=>{if(ps.flat().some(x=>x===null))return;for(let j=0;j<3;j++)line([ps[j][0],0,ps[j][2]],[ps[(j+1)%3][0],0,ps[(j+1)%3][2]],f?'#ad8552':'#438b63',3)});
let missing=[];['gold',me.value].forEach((k,n)=>{let f=r.forces[k].force[i],cop=r.forces[k].cop[i];f.forEach((force,foot)=>{if(force.some(v=>v===null))return;let p=cop[foot];if(p.some(v=>v===null)){missing.push(k+' '+(foot?'R':'L'));p=[poly[foot].reduce((s,p)=>s+(p[0]||0),0)/3,0,poly[foot].reduce((s,p)=>s+(p[2]||0),0)/3]}let end=p.map((x,j)=>x+force[j]*.6);line(p,end,n?'#286cd1':'#162b3b',n?3:5);let q=project(end);ctx.fillStyle=n?'#286cd1':'#162b3b';ctx.beginPath();ctx.arc(...q,5,0,Math.PI*2);ctx.fill()})});let c=r.COM[i];if(c.every(v=>v!==null)){let q=project(c);ctx.fillStyle='#666';ctx.beginPath();ctx.arc(...q,6,0,Math.PI*2);ctx.fill()}
document.getElementById('status').textContent='t='+r.time[i].toFixed(3)+' s · scored='+r.eligible[i]+' · L/R state='+r.states[i]+' · COP N/A: '+(missing.join(', ')||'无');}
tr.onchange=()=>{fr.value=0;draw()};[me,fr,an].forEach(x=>x.oninput=draw);draw();</script>'''.replace('__DATA__',json.dumps(examples,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    p=OUT/'review3d.html';p.write_text(html);write(OUT/'review3d.json',dict(artifact=asset(p),cases=[dict(name=r['name'],condition=r['condition'],display_frames=len(r['time'])) for r in examples],selection='Declared condition/subject round-robin, lexical first trial; display every4 grid samples; full scores unchanged'))
    print('review examples',len(examples),'bytes',p.stat().st_size,flush=True)


if __name__=='__main__':main()
