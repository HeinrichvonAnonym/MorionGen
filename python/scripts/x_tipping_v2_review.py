"""Offline rigid-body reviewer: full curves and paired controls on identical axes."""
import json
import numpy as np
from x_tipping_v2_inputs import *
from x_tipping_v2_geometry import CASES
from x_tipping_review import finite_json,TEMPLATE as ORIGINAL
from motiogen.evalkit.alignment.core.s8_core2a_math import wrench_components
from motiogen.evalkit.alignment.core.s8_core2a_propagation import resample
TEMPLATE=ORIGINAL.replace('X-Tip / 贴地倾倒与时间压缩','X-Tip v2 / 整身刚体倾倒与时间压缩').replace('X-Tip · 冻结 J','X-Tip v2 · 冻结 J').replace('height:190px','height:320px')
TEMPLATE=TEMPLATE.replace('<button id="play">播放</button>','<button id="play">播放</button><label>倍速 <select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label>')
TEMPLATE=TEMPLATE.replace("options('case',Object.entries(row.clips).map(([k,v])=>[k,v.title]));caseChange();","options('case',Object.entries(row.clips).map(([k,v])=>[k,v.title]));$('case').value='rigid_forward_20';caseChange();")
TEMPLATE=TEMPLATE.replace("carry+=Math.max(0,t-last);","carry+=Math.max(0,t-last)*(+$('speed').value||1);")
TEMPLATE=TEMPLATE.replace('源缺口／导数边缘／观测不足／预测缺失','运动学源缺口／原生计算或预测失败')
TEMPLATE=TEMPLATE.replace('foot_drift=', 'sole_vertex_drift=').replace('灰蓝：原动作；橙红：注入；','灰蓝：原动作；橙红：注入。曲线灰色虚线为 control，亮色实线为注入，同一纵轴；压缩工况横轴显示缩短后的物理秒。')
TEMPLATE=TEMPLATE.replace("polygon(clip.polygons[i][f],f?'#d6a2e3':'#82cddd');", "polygon(clip.polygons[i][f],f?'#d6a2e3':'#82cddd');for(let v=0;v<clip.polygons[i][f].length;v++)line(clip.polygons[i][f][v],clip.polygons[i][f][(v+1)%clip.polygons[i][f].length],f?'#d6a2e3':'#82cddd',2);")
start=TEMPLATE.index('const [cw,ch]=resize(cc);');end=TEMPLATE.index("\n$('actor').onchange",start)
TEMPLATE=TEMPLATE[:start]+'''const [cw,ch]=resize(cc);ct.clearRect(0,0,cw,ch);for(let k=0;k<2;k++){
const vals=k?clip.curve_m:clip.curve_f,base=k?clip.control_m:clip.control_f,col=k?'#ff626a':'#ffa34f',top=k*ch/2+25,bottom=(k+1)*ch/2-25,left=65,right=cw-25,max=Math.max(.01,...vals.filter(v=>v!==null),...base.filter(v=>v!==null));
ct.strokeStyle='#425b6f';ct.strokeRect(left,top,right-left,bottom-top);ct.fillStyle=col;ct.fillText((k?'3D COM 力矩残余 (BW·H)':'3D 合力残余 (BW)')+'  灰虚线 control / 亮实线 injection',left,top-8);ct.fillText(max.toFixed(3),left-55,top+5);ct.fillText('0',left-15,bottom);ct.fillText('0 s',left,bottom+16);ct.fillText((clip.curve_time.at(-1)-clip.curve_time[0]).toFixed(2)+' s',right-50,bottom+16);
for(const [series,color,dashed] of [[base,'#a6b7c6',true],[vals,col,false]]){ct.beginPath();ct.setLineDash(dashed?[6,4]:[]);ct.lineWidth=dashed?1.8:2.2;let open=false;series.forEach((v,j)=>{if(v===null){open=false;return;}const x=left+j/(series.length-1)*(right-left),y=bottom-v/max*(bottom-top);if(open)ct.lineTo(x,y);else ct.moveTo(x,y);open=true;});ct.strokeStyle=color;ct.stroke();}ct.setLineDash([]);
const x=left+(clip.time[i]-clip.curve_time[0])/(clip.curve_time.at(-1)-clip.curve_time[0])*(right-left);ct.beginPath();ct.moveTo(x,top);ct.lineTo(x,bottom);ct.strokeStyle='#ecf0f6';ct.stroke();}}
''' +TEMPLATE[end:]

def render(data):
    text=json.dumps(finite_json(data),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    return TEMPLATE.replace('__PAYLOAD__',text)

def main():
    reg=read(OUT/'registration.json');data=[]
    selected=sorted([r for r in reg['routes'] if r['label'] in ('ardy','motionlcm','R_K')],key=lambda r:(r['actor_id'],r['family']!='low_dynamic',r['label']!='ardy',r['window_id'],r['label']))
    for r in selected:
        require_actor(r['actor_id']);dest=OUT/'runs'/r['window_id']/r['label'];clean=arrays(r['actor_id'],read(dest/'control.json')['arrays']);clips={}
        for name,kind,d in CASES:
            receipt=read(dest/(name+'.json'));z=arrays(r['actor_id'],receipt['arrays']);ids=np.unique(np.r_[np.arange(0,len(z['time']),max(1,int(np.ceil(len(z['time'])/124)))),len(z['time'])-1])
            f,cop,_=wrench_components(z['J_wrench']);eligible=z['eligible']&np.isfinite(z['J_force'])&np.isfinite(z['J_moment_com'])
            cb=np.r_[True,np.diff(clean['segment_id'])!=0];cv=clean['eligible']&np.isfinite(clean['J_force'])
            clips[name]=dict(title=name,time=z['time'][ids],skeleton=z['skeleton'][ids],polygons=z['polygons'][ids],active=z['active'][ids],COM=z['COM'][ids],outside=z['outside'][ids],force=f[ids],cop=cop[ids],f=z['J_force'][ids],m=z['J_moment_com'][ids],drift=z['foot_drift'][ids],eligible=eligible[ids],tilt=z['tilt'][ids],constraints='0.000e+00' if receipt['constraints']['J']['numerical_zero_at_1e_9'] else '见审计',note='整身刚体；内部角不变；整体最低点保留；脚缘最大抬高 '+format(receipt['geometry']['heel_or_edge_lift_max_m']*100,'.2f')+' cm；接触切换 '+str(receipt['geometry']['contact_switch_frames'])+' 帧',curve_time=z['time'],curve_f=z['J_force'],curve_m=z['J_moment_com'],control_f=resample(clean['time'],clean['J_force'],cv,cb,z['phase_time']),control_m=resample(clean['time'],clean['J_moment_com'],cv,cb,z['phase_time']))
        points=np.concatenate([c[k].reshape(-1,3) for c in clips.values() for k in ('skeleton','polygons','COM')]);points=points[np.isfinite(points).all(1)];lo=points.min(0);hi=points.max(0);lo[1]=min(0.,lo[1]);center=(lo+hi)/2;radius=max(.8,float(np.linalg.norm((hi-lo)/2)))
        data.append(dict(actor=r['actor_id'],window=r['window_id'],family=r['family'],label=r['label'],bw=ANTHRO[r['actor_id']][0]*9.80665,clips=clips,view_center=center,view_radius=radius))
    path=OUT/'tipping_v2_review3d.html'
    if path.exists():raise RuntimeError('no_HTML_overwrite')
    path.write_text(render(data));write(OUT/'review_receipt.json',dict(html=asset(path),routes=len(data),actors=sorted({r['actor'] for r in data}),clips=sum(len(r['clips']) for r in data),default={k:data[0][k] for k in ('actor','window','label','family')},default_case='rigid_forward_20',full_curve_samples=True,external_resources=0))
    print(path,flush=True)
if __name__=='__main__':main()
