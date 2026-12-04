/* Execute the delivered script against a strict, synthetic canvas/DOM.
 * No browser automation, network, rendering engine or external resources. */
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2],'utf8');
const payload=html.match(/<script id="payload" type="application\/json">([\s\S]*?)<\/script>/)[1];
const code=html.match(/<\/script><script>([\s\S]*?)<\/script>/)[1];
assert(!/\bNaN\b|\bInfinity\b|<script[^>]*src=|fetch\(/.test(html));
let operations=0,bodyPoints=0;
const finite=(...a)=>{assert(a.every(Number.isFinite),'nonfinite canvas coordinate');operations++;};
const ctx={setTransform:finite,clearRect:finite,beginPath(){},moveTo:finite,lineTo:finite,arc:finite,setLineDash(a){assert(a.every(Number.isFinite));},stroke(){},fill(){},closePath(){},strokeRect:finite,fillText(t,...a){finite(...a);}};
ctx.arc=function(x,y,r,...a){finite(x,y,r,...a);if(r===3||r===10){bodyPoints++;assert(x-r>=0&&x+r<=1100&&y-r>=0&&y+r<=530,'skeleton clipped by camera');}};
const elements={};
function element(id){return elements[id]??= {value:({yaw:-40,pitch:20,frame:0,speed:1})[id]??'',checked:true,textContent:id==='payload'?payload:'',max:0,
    replaceChildren(...v){this.children=v;this.value=v[0]?.value??'';},getContext(){return ctx;},getBoundingClientRect(){return {width:1100,height:id==='curves'?320:530};}};}
const context=vm.createContext({document:{getElementById:element,createElement(){return {};}},devicePixelRatio:1,window:{},requestAnimationFrame(){},console});
vm.runInContext(code,context);assert.equal(vm.runInContext('row.label',context),'ardy');assert.equal(vm.runInContext('row.family',context),'low_dynamic');assert.equal(elements.case.value,'rigid_forward_20');let cases=0;
vm.runInContext(`for(let ri=0;ri<DATA.length;ri++){$('window').value=ri;windowChange();for(const k of Object.keys(row.clips)){$('case').value=k;caseChange();for(let f=0;f<clip.time.length;f++){$('frame').value=f;draw();}$('overlay').checked=false;$('yaw').value=180;$('pitch').value=80;draw();$('overlay').checked=true;}}`,context);
vm.runInContext(`for(const a of new Set(DATA.map(r=>r.actor))){$('actor').value=a;actor();if(row.actor!==a)throw Error('actor selector');}for(const k of ['control','compression_1.5','compression_2.0']){$('case').value=k;caseChange();const before=+$('frame').value,step=Math.max(4,(clip.time[1]-clip.time[0])*1000);$('play').onclick();tick(10000);for(let i=1;i<=60;i++)tick(10000+i*1000/60);if(+$('frame').value!==(before+Math.floor((1000+1e-7)/step))%clip.time.length)throw Error('physical playback clock');$('play').onclick();}`,context);
const data=JSON.parse(payload);cases=data.reduce((n,r)=>n+Object.keys(r.clips).length,0);
for(const r of data)for(const c of Object.values(r.clips))assert(c.curve_time.length===c.curve_f.length&&c.curve_time.length===c.curve_m.length&&c.curve_time.length>=c.time.length,'full curve samples');
for(const r of data)for(const c of Object.values(r.clips)){for(const field of ['curve_f','curve_m','control_f','control_m'])assert(c[field].filter(x=>x!==null).length/c[field].length>.9,'full kinematic curves');}
assert(html.includes('setLineDash(dashed?[6,4]:[])'));assert(!/https?:\/\//.test(html));
console.log(JSON.stringify({windows:data.length,cases,display_frames:data.reduce((n,r)=>n+Object.values(r.clips).reduce((m,c)=>m+c.time.length,0),0),full_curve_samples:data.reduce((n,r)=>n+Object.values(r.clips).reduce((m,c)=>m+c.curve_time.length,0),0),canvas_numeric_operations:operations,body_points_inside_viewport:bodyPoints,NaN:false,external_resources:0,verification:'synthetic DOM/canvas execution; local browser disabled by Work settings'}));
