/* Network recovery tests execute page logic with a minimal DOM, not a browser. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {test} = require('node:test');
const html = fs.readFileSync(process.env.DASHBOARD_HTML || path.resolve(__dirname, '../../utils/motiogen/evalkit/alignment/dashboard.html'), 'utf8');
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const pageVersion = source.match(/const pageVersion='([^']+)'/)[1];

class Element {
  constructor() { this.children=[]; this.textContent=''; this.value=''; this.checked=true; this.className=''; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children=[...nodes]; }
  scrollIntoView(options) { this.lastScroll=options; }
}
const fixture = {
  gate: {status:'not_passed',required:64,passed:0,deferred:2,k2_0_allowed:false},
  sources: [{id:'collaborate_bvh',title:'BVH',kind:'bvh',state:'available',actors:[],
    counts:{registered:0,admitted:0,excluded:0,retained:0,mapped:0,numeric_evaluated:0},
    detail:'',remaining:'',evidence:[]}], baselines:[], jobs:[],
  generated_at:'2026-11-25T12:00:00Z',latest_evidence_at:'2026-11-25T11:00:00Z'
};
const settled = () => new Promise(resolve => setImmediate(resolve));

function page(fetch, protocol='http:', savedView=null) {
  const elements=new Map(), timers=new Map(), intervals=new Map(), events={}, storage=new Map(); let serial=0,reloads=0;
  if(savedView)storage.set('osimDashboardView',JSON.stringify(savedView));
  const get=id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);};
  const context={document:{getElementById:get,createElement:()=>new Element(),hidden:false,
      addEventListener:(name,fn)=>{events[name]=fn;}},
    window:{addEventListener:(name,fn)=>{events[name]=fn;}},
    location:{protocol,reload:()=>{reloads++;}},fetch,Date,AbortController,
    sessionStorage:{getItem:key=>storage.get(key)||null,setItem:(key,value)=>storage.set(key,value),removeItem:key=>storage.delete(key)},
    setTimeout:(fn,ms)=>{const id=++serial;timers.set(id,{fn,ms});return id;},
    clearTimeout:id=>timers.delete(id),setInterval:(fn,ms)=>intervals.set(ms,fn)};
  vm.runInNewContext(source,context);
  return {get,timers,events,intervals,storage,reloads:()=>reloads};
}
function abortedFetch(signal) {
  return new Promise((resolve,reject)=>signal.addEventListener('abort',()=>reject(new Error('aborted')),{once:true}));
}
const success = async()=>({ok:true,json:async()=>structuredClone(fixture)});

test('development pilot displays the sealed split and clears pilot results on failed refresh',async()=>{
  const d=structuredClone(fixture);d.handoff={status:'development_pilot',development_count:16,
    heldout_sealed_count:9,target_ready_count:2,source_admitted_count:25,baseline_scoped_passed:8,pilot_summaries:[]};
  let failed=false;const p=page(async()=>failed?{ok:false,status:503}:{ok:true,json:async()=>structuredClone(d)});
  await settled();assert.match(p.get('handoff-summary').textContent,/16 Dev \/ 9 Held-Out Sealed.*2\/16 Dev.*2\/25/);
  assert.match(p.get('handoff-summary').textContent,/全局 A=false.*降级拟合与动力学未运行/);
  failed=true;await p.get('refresh').onclick();await settled();
  assert.match(p.get('handoff-summary').textContent,/均关闭/);assert.equal(p.get('pilot-summary').children.length,0);
});

test('handoff distinguishes 25 source admissions, zero ready targets and eight scoped bindings', async()=>{
  const d=structuredClone(fixture);
  d.handoff={source_admitted_count:25,target_ready_count:0,baseline_scoped_passed:8,
    contract:{url:'/evidence/handoff',label:'A→K contract',sha256:'abc'}};
  const p=page(async()=>({ok:true,json:async()=>structuredClone(d)}));await settled();
  assert.match(p.get('handoff-summary').textContent,/来源准入 25 位.*目标模型就绪 0 份.*8\/8/);
  assert.match(p.get('handoff-summary').textContent,/全局 A=false.*尚未运行/);
  assert.equal(p.get('k2').textContent,'尚未启动');
  assert.equal(p.get('handoff-evidence').children[0].href,'/evidence/handoff');
});

test('failed refresh revokes scoped display instead of retaining stale admission', async()=>{
  const d=structuredClone(fixture);
  d.handoff={source_admitted_count:25,target_ready_count:0,baseline_scoped_passed:8};
  d.baselines=[{method:'dart',title:'DART',actor:'SMPL-X',numeric_passed:true,
    scoped_binding_passed:true,scoped_binding_scope:'参数FK',remaining:'39.53 mm 双通道',evidence:[]}];
  let failed=false;
  const p=page(async()=>failed?{ok:false,status:503}:{ok:true,json:async()=>structuredClone(d)});await settled();
  failed=true;p.intervals.get(30000)();await settled();
  const text=e=>e.textContent+' '+e.children.map(text).join(' ');
  assert.match(p.get('handoff-summary').textContent,/证据不可核验.*均关闭/);
  assert.doesNotMatch(text(p.get('baselines')),/scoped绑定通过/);
  assert.match(p.get('network').textContent,/更新失败/);
  failed=false;p.get('refresh').onclick();await settled();
  assert.match(p.get('handoff-summary').textContent,/来源准入 25 位/);
});

test('hung request times out, permits retry, and updates the last successful read', async()=>{
  let calls=0;
  const p=page((url,options)=>++calls===1?abortedFetch(options.signal):success());
  [...p.timers.values()].find(t=>t.ms===60000).fn();await settled();
  assert.match(p.get('network').textContent,/连接超过 60 秒未响应/);
  assert.equal(p.get('refresh').textContent,'立即刷新');
  await p.get('refresh').onclick();
  assert.equal(p.get('network').textContent,'已读取最新证据');
  assert.match(p.get('last-success').textContent,/最近成功读取/);
  assert.equal(p.get('gate').textContent,'尚未通过');
  assert.equal(p.timers.size,0);
});

test('full evidence verification can span a refresh tick without overlapping requests',async()=>{
  let calls=0,complete;
  const p=page(()=>{calls++;return new Promise(resolve=>{complete=resolve;});});
  assert.equal([...p.timers.values()][0].ms,60000);
  p.intervals.get(30000)();await settled();assert.equal(calls,1);
  complete({ok:true,json:async()=>structuredClone(fixture)});await settled();
  assert.equal(p.get('network').textContent,'已读取最新证据');
  assert.equal(p.timers.size,0);
  p.intervals.get(30000)();await settled();assert.equal(calls,2);
});

test('manual reconnect supersedes an outstanding request without stale errors', async()=>{
  let calls=0;
  const p=page((url,options)=>++calls===1?abortedFetch(options.signal):success());
  await p.get('refresh').onclick();await settled();
  assert.equal(calls,2);
  assert.equal(p.get('network').textContent,'已读取最新证据');
  assert.equal(p.get('refresh').textContent,'立即刷新');
  assert.equal(p.timers.size,0);
});

test('temporary HTTP failure keeps the previous rows and reconnects on return', async()=>{
  let calls=0;
  const p=page(()=>++calls===2?Promise.resolve({ok:false,status:503}):success());
  await settled();const previous=p.get('sources').children[0];
  await p.get('refresh').onclick();
  assert.match(p.get('network').textContent,/503.*保留上一次结果/);
  assert.equal(p.get('sources').children[0],previous);
  p.events.visibilitychange();await settled();
  assert.equal(p.get('network').textContent,'已读取最新证据');
});

test('static file reports the live URL instead of pretending to refresh', async()=>{
  const p=page(()=>{throw new Error('must not fetch');},'file:');await settled();
  assert.match(p.get('network').textContent,/静态文件/);
  assert.match(html,/href="http:\/\/127\.0\.0\.1:8768\/"/);
});

test('existing source navigation opens actor cards containing current metrics and original evidence links', async()=>{
  const d=structuredClone(fixture);
  d.sources[0].actors=[{actor_id:'bvh/test',admission:'admit',mapping:'osim',numeric_passed:true,
    A_status:'not_certified',issues:[],numerical_error:{frames:1337599,FK_frames:11207,
      position_max_m:8.261644651e-14,rotation_max_rad:2.897735573e-15},
    evidence:{url:'/evidence/bvh-original',label:'original'}}];
  d.sources.push({...structuredClone(d.sources[0]),id:'andy_xsens',title:'Andy Xsens C3D',kind:'xsens',
    actors:[{actor_id:'andy/test',admission:'admit',mapping:'clusters',A_status:'not_certified',issues:[],
      native_observation_conversion:{sites:127,point_max_m:5.92e-16,frames:1000,records:15,passed:true,evidence:{url:'/evidence/native',label:'native'}},
      point_mapping_conversion:{records:15,frames:1000,fields:64,unique_fields:53,ambiguous_fields:11,
        parts:{Head:{withheld_error_max_m:.00034,unique_contradicted_point_frames:0}},evidence:{url:'/evidence/c3d',label:'c3d'}}}]});
  d.sources.push({...structuredClone(d.sources[0]),id:'andy_optical',title:'Andy Optical',kind:'andy_optical',
    actors:[{actor_id:'andy/test',admission:'admit',mapping:'surface',A_status:'not_certified',issues:[],
      cross_source_fixed_mapping:{status:'fixed_cross_source_mapping_evaluated',records:15,frames:1000,
        groups:{RightUpperArm:{maximum_record_site_median_m:.0343,maximum_m:.265}},evidence:{url:'/evidence/optical',label:'optical'}}}]});
  d.andy_comparison={policy:'相同验证分母；整套候选',actors:[{actor_id:'andy/test',latest_status:'complete',
    latest:{validation_records:13,expected_validation_records:13,validation_frames:1000,
      position_max_m:.012,implementation_passed:true},
    candidates:[{label:'源声明固定连接',position_max_m:.01}],
    best:{label:'源声明固定连接',position_max_m:.01,upper_parts_max_m:.002},evidence:[]}]};
  const p=page(async()=>({ok:true,json:async()=>d}));await settled();
  const content=e=>e.textContent+' '+e.children.map(content).join(' ');
  assert.match(content(p.get('actors')),/8\.262e-14 m/);
  assert.match(content(p.get('actors')),/11,207/);
  const actor=p.get('actors').children[0];
  assert.equal(actor.children.find(e=>e.href).href,'/evidence/bvh-original');
  assert.equal(actor.children.find(e=>e.href).target,'_blank');
  p.get('sources').children[1].children[0].children[0].onclick();
  assert.equal(p.get('actors-title').textContent,'Andy Xsens C3D · 演员明细');
  assert.equal(p.get('actors-title').lastScroll.behavior,'smooth');
  assert.match(content(p.get('actors')),/12\.000 mm/);
  assert.match(content(p.get('actors')),/源声明固定连接 · 10\.000 mm/);
  assert.match(content(p.get('actors')),/2\.000 mm/);
  assert.match(content(p.get('actors')),/C3D 资格独立/);
  assert.match(content(p.get('actors')),/127 个局部点/);
  assert.match(content(p.get('actors')),/53 个归属明确，11 个归属仍有歧义/);
  assert.match(content(p.get('actors')),/0\.340 mm/);
  assert.equal(p.get('actors').children[0].children.find(e=>e.href==='/evidence/c3d').target,'_blank');
  p.get('sources').children[2].children[0].children[0].onclick();
  assert.equal(p.get('actors-title').textContent,'Andy Optical · 演员明细');
  assert.match(content(p.get('actors')),/34\.300 mm/);
  assert.match(content(p.get('actors')),/不等于完整肩连接/);
  assert.equal(p.get('actors').children[0].children.find(e=>e.href).href,'/evidence/optical');
  assert.equal(p.get('gate').textContent,'尚未通过');
  assert.doesNotMatch(html,/id="andy-comparisons"|id="bvh-numerics"/);
  assert.equal((html.match(/<section>/g)||[]).length,4);
});

test('current C3D card derives capability counts and keeps conditional ownership explicit', async()=>{
  const d=structuredClone(fixture);
  d.sources[0]={...d.sources[0],id:'andy_xsens',title:'Andy Xsens C3D',kind:'xsens',
    actors:[{actor_id:'andy/test',admission:'admit',mapping:'clusters',A_status:'not_certified',issues:[],
      component_reuse:{components:['native_points','native_angles'],evidence:{url:'/evidence/reuse',label:'reuse'}},
      point_mapping_conversion:{records:15,frames:1000,fields:64,unique_fields:64,ambiguous_fields:0,conditional_fields:11,
        parts:{T8:{full_rotation_produced:true,withheld_unique_points:['pT4'],withheld_error_max_m:.0004,unique_contradicted_point_frames:0},
               RightForeArm:{full_rotation_produced:true,withheld_unique_points:[],unique_contradicted_point_frames:0},
               Neck:{full_rotation_produced:false,withheld_unique_points:[],unique_contradicted_point_frames:0}},
        evidence:{url:'/evidence/current-c3d',label:'current'}}}]};
  const p=page(async()=>({ok:true,json:async()=>d}));await settled();
  const content=e=>e.textContent+' '+e.children.map(content).join(' ');
  const text=content(p.get('actors'));
  assert.match(text,/53 个源声明唯一、11 个条件推断归属已冻结/);
  assert.match(text,/2 个身体段可构造框架，其中 1 个有额外点验证、1 个没有；1 个未产生完整旋转/);
  assert.match(text,/原生点 \/ 角度：复用/);
  assert.doesNotMatch(text,/原生点 \/ C3D \/ 角度：复用/);
  assert.match(text,/胸段未参与定姿的点：最大 0\.400 mm/);
  assert.equal(p.get('actors').children[0].children.find(e=>e.href==='/evidence/current-c3d').target,'_blank');
  assert.equal(p.get('gate').textContent,'尚未通过');
});

test('fixed rotation necessity stays inside the original optical card and does not grant A', async()=>{
  const d=structuredClone(fixture);
  d.sources[0]={...d.sources[0],id:'andy_optical',title:'Andy Optical',kind:'andy_optical',
    actors:[{actor_id:'andy/test',admission:'admit',mapping:'clusters',A_status:'not_certified',issues:[],
      fixed_rotation_necessity:{records:15,frames:1000,
        groups:{Head_relative_T8:{index_stride_120:{maximum_record_p95_bound_rad:.2}}},
        evidence:{url:'/evidence/fixed-rotation',label:'fixed rotation'}}}]};
  const p=page(async()=>({ok:true,json:async()=>d}));await settled();
  const content=e=>e.textContent+' '+e.children.map(content).join(' ');
  assert.match(content(p.get('actors')),/头—胸端点拟合下界：最差记录姿态对 P95 11\.46°/);
  assert.match(content(p.get('actors')),/不使用光学骨盆支撑/);
  assert.match(content(p.get('actors')),/不是逐帧误差、测量容差或完整肩颈资格/);
  assert.equal(p.get('actors').children[0].children.find(e=>e.href==='/evidence/fixed-rotation').target,'_blank');
  assert.equal(p.get('gate').textContent,'尚未通过');
  assert.equal((html.match(/<section>/g)||[]).length,4);
});

test('independent optical candidates show measured errors and partial evidence without restoring admission', async()=>{
  const d=structuredClone(fixture);
  const metrics={records:13,passed_records:0,failed_records:13,insufficient_records:0,
    capability:'surface_frame_and_points',markers:['a','b','c','d'],position_p95_m_max:.00353,
    pose_group_position_p95_m_max:.004,rotation_p95_deg_max:1.28,pose_group_rotation_p95_deg_max:1.5,
    independent_validation_samples:100,original_withheld_samples:120,support_position_p95_m_max:.006};
  d.sources[0]={...d.sources[0],id:'andy_optical',title:'Andy Optical',kind:'andy_optical',
    actors:[{actor_id:'andy/test',admission:'retained_pending_admission',mapping:'osim',numeric_passed:true,
      A_status:'not_certified',issues:[],independent_optical:{original_records:15,validation_records:13,model:{path:'frozen.osim'},
        quality_counts:{reliable_original_marker_samples:1000,original_marker_samples:1200,repaired_marker_samples:10,unresolved_marker_samples:190},
        parts:{Head:metrics,Neck:{...metrics,capability:'point_only',markers:['C7'],position_p95_m_max:null,insufficient_records:13}},
        fixed_geometry_necessity:{refuted_rigid_attachment_parts:{Head:['a/b']},evidence:{url:'/evidence/rigid-pair',label:'necessary condition'}},
        evidence:{url:'/evidence/independent-optical',label:'current'}}}]};
  const p=page(async()=>({ok:true,json:async()=>d}));await settled();
  const content=e=>e.textContent+' '+e.children.map(content).join(' ');
  const text=content(p.get('actors'));
  assert.match(text,/3\.530 mm \/ 1\.280°/);
  assert.match(text,/支撑点重构最差动作 P95 6\.000 mm/);
  assert.match(text,/C7 附着区域：C7，位置观测；13\/13 条缺独立验证/);
  assert.match(text,/重新复核/);
  assert.match(text,/修复点不进入标定或独立验收分母/);
  assert.match(text,/历史刚体附着诊断存在跨动作点距矛盾：Head/);
  assert.match(text,/不据此认定骨长错误或自动除名/);
  assert.equal(p.get('actors').children[0].children.find(e=>e.href==='/evidence/independent-optical').target,'_blank');
  assert.equal(p.get('gate').textContent,'尚未通过');
  assert.equal((html.match(/<section>/g)||[]).length,4);
});

test('published global IK metrics keep original navigation and do not grant qualification', async()=>{
  const d=structuredClone(fixture);
  d.sources[0]={...d.sources[0],id:'andy_optical',title:'Andy Optical',kind:'andy_optical',
    actors:[{actor_id:'andy/test',admission:'retained_pending_admission',mapping:'osim',numeric_passed:null,
      A_status:'not_certified',issues:[],articulated_optical:{phase:'completed_diagnostics',
        completed_records:15,original_records:15,validation_records:13,regions:{head:.04},
        worst_record_whole_body_p95_m:.05,whole_body:{p50_m:.01,p95_m:.035,p99_m:.07},
        pooled_regions:{head:{p95_m:.03}},head_pair_deviation_p95_m_range:[.002,.01],
        reliable_reconstruction_samples:1000,numerical_failure_frames:20,evaluated_frames:100,
        evidence:{url:'/evidence/articulated',label:'frozen actor and raw denominator'}}}]};
  const p=page(async()=>({ok:true,json:async()=>d}));await settled();
  const content=e=>e.textContent+' '+e.children.map(content).join(' ');
  const text=content(p.get('actors'));
  assert.match(text,/全身铰链 IK/);assert.match(text,/P95 35\.000 mm/);
  assert.match(text,/head：合并 P95 30\.000 mm · 最差动作 P95 40\.000 mm/);
  assert.match(text,/数值预算未收敛帧 20\/100/);
  assert.match(text,/不是单独传感器噪声/);
  assert.match(text,/工程阈值待实际分布后由用户确认/);
  assert.equal(p.get('actors').children[0].children.find(e=>e.href==='/evidence/articulated').target,'_blank');
  assert.equal(p.get('gate').textContent,'尚未通过');
  assert.equal((html.match(/<section>/g)||[]).length,4);
});

test('30-second refresh replaces selected actor metrics and evidence without resetting search', async()=>{
  const d=structuredClone(fixture);
  const actor={actor_id:'andy/2274',admission:'retained_pending_admission',admission_label:'源处置待审',mapping:'osim',
    A_status:'not_certified',issues:[],current_stage:{state:'pending_review',label:'全 15 条运行完成 · 工程验收待审',
      version:'andy_full_v3 / andy_distributions_v3',updated_at:'2026-11-27T08:00:00Z',evidence_sha256:'1234567890abcdef'},
    articulated_optical:{model_family:'andy_PiG_tracking_17',phase:'completed_diagnostics',completed_records:15,
      original_records:15,validation_records:13,regions:{Head:.04},worst_record_whole_body_p95_m:.03,
      whole_body:{p50_m:.004,p95_m:.01608,p99_m:.03},pooled_regions:{Head:{p95_m:.031187}},
      all_record_regions:{Head:{p95:.03013}},reliable_reconstruction_samples:6813865,numerical_failure_frames:92,evaluated_frames:171630,
      all_records:{motions:15,frames:200540,converged_frames:200439,converged_fraction:200439/200540,
        numerical_budget_failure_frames:101,no_observation_frames:0,counts:{raw_42_samples:8422680},
        fit_errors_m:{n:7964425,rms:.008,p50:.0045,p90:.0116,p95:.01614,p99:.028,max:.181}},
      evidence:{url:'/evidence/previous',label:'previous'}}};
  d.sources.push({...structuredClone(d.sources[0]),id:'andy_optical',title:'Andy Optical',kind:'andy_optical',actors:[actor]});
  const p=page(async()=>({ok:true,json:async()=>structuredClone(d)}));await settled();
  p.get('sources').children[1].children[0].children[0].onclick();
  p.get('search').value='2274';p.get('search').oninput();
  const previous=p.get('actors').children[0];
  actor.articulated_optical.all_records.fit_errors_m.p95=.015521;
  actor.articulated_optical.evidence={url:'/evidence/current',label:'current'};
  actor.current_stage.updated_at='2026-11-27T09:00:00Z';
  p.intervals.get(30000)();await settled();
  const content=e=>e.textContent+' '+e.children.map(content).join(' ');
  const current=p.get('actors').children[0],text=content(current);
  assert.notEqual(current,previous);
  assert.equal(p.get('actors-title').textContent,'Andy Optical · 演员明细');
  assert.equal(p.get('search').value,'2274');
  assert.match(text,/全 15 条：P95 15\.521 mm/);
  assert.doesNotMatch(text,/16\.140 mm/);
  assert.match(text,/全部非标定动作：中位 4\.000 mm · P95 16\.080 mm/);
  assert.match(text,/Head：全15条 P95 30\.130 mm · 非标定合并 P95 31\.187 mm/);
  assert.match(text,/全 15 条数值收敛 99\.950%（200,439\/200,540 帧）/);
  assert.match(text,/原始可靠点 7,964,425 \/ 原始42点总分母 8,422,680/);
  assert.match(text,/源处置待审.*全 15 条运行完成 · 工程验收待审/);
  assert.match(text,/2026\/11\/27 17:00:00/);
  assert.equal(current.children.find(e=>e.href==='/evidence/current').target,'_blank');
  assert.equal(p.get('k2').textContent,'尚未启动');
});

test('renderer revision reloads the page and restores the selected source and actor filter', async()=>{
  const d=structuredClone(fixture);d.dashboard_version=pageVersion;
  d.sources.push({...structuredClone(d.sources[0]),id:'andy_optical',title:'Andy Optical',kind:'andy_optical'});
  const p=page(async()=>({ok:true,json:async()=>structuredClone(d)}));await settled();
  p.get('sources').children[1].children[0].children[0].onclick();p.get('search').value='2274';
  d.dashboard_version='different-renderer-revision';
  p.intervals.get(30000)();await settled();
  assert.equal(p.reloads(),1);
  assert.match(p.get('network').textContent,/页面版本已更新/);
  const view=JSON.parse(p.storage.get('osimDashboardView'));
  d.dashboard_version=pageVersion;
  const restored=page(async()=>({ok:true,json:async()=>structuredClone(d)}),'http:',view);await settled();
  assert.equal(restored.get('actors-title').textContent,'Andy Optical · 演员明细');
  assert.equal(restored.get('search').value,'2274');
  assert.equal(restored.storage.has('osimDashboardView'),false);
  assert.equal(restored.reloads(),0);
});

test('BVH scoped certificate is shown separately from the global gate and excluded actors', async()=>{
  const d=structuredClone(fixture);
  const actor={actor_id:'LAB/S01',admission:'admit',mapping:'osim',A_status:'not_certified',issues:[],
    current_stage:{state:'passed_scoped',label:'运动学表征与已声明 ROM 绑定通过',version:'bvh_certificates_v1',
      updated_at:'2026-11-27T08:00:00Z',evidence_sha256:'1234567890abcdef'}};
  d.sources[0].actors=[actor,{actor_id:'LAB/excluded',admission:'exclude',mapping:'excluded',A_status:'not_certified',issues:[]}];
  const p=page(async()=>({ok:true,json:async()=>d}));await settled();
  const content=e=>e.textContent+' '+e.children.map(content).join(' ');
  assert.match(content(p.get('actors').children[0]),/运动学表征与已声明 ROM 绑定通过.*全局 A 尚未通过/);
  assert.doesNotMatch(content(p.get('actors').children[1]),/ROM 绑定通过|演员证书通过/);
  assert.equal(p.get('gate').textContent,'尚未通过');
});

test('served snapshot renders every current actor with the published denominators', {skip:!process.env.DASHBOARD_SNAPSHOT}, async()=>{
  const d=JSON.parse(fs.readFileSync(process.env.DASHBOARD_SNAPSHOT,'utf8'));
  const p=page(async()=>({ok:true,json:async()=>d}));await settled();
  const content=e=>e.textContent+' '+e.children.map(content).join(' ');
  assert.equal(p.reloads(),0);
  const bvh=d.sources.find(s=>s.id==='collaborate_bvh');
  assert.equal(p.get('actors').children.length,bvh.actors.length);
  if(d.handoff?.status==='development_pilot'){
    assert.equal(bvh.actors.length,16);
    assert.equal(d.handoff.actors.filter(a=>a.partition==='heldout_test').length,9);
    assert.ok(d.handoff.actors.filter(a=>a.partition==='heldout_test').every(a=>!a.k2_0_scoped_allowed&&!a.evidence));
    if(['v3','v3.1','v3.2','v3.3'].includes(d.handoff.actor_version)){
      assert.equal(d.handoff.actors.filter(a=>a.target_model_ready).length,16);
      assert.equal(d.handoff.actors.filter(a=>a.target_reason==='target_not_ready').length,0);
      assert.match(p.get('handoff-summary').textContent,/16\/16 Dev.*16\/25/);
      assert.equal(p.get('pilot-summary').children.length,16);
      assert.match(content(p.get('pilot-summary')),/knee_below_140.*knee_at_140/);
      assert.match(content(p.get('pilot-summary')),/原生残余逆动力学抽检.*未授予惯性\/力学资格/);
      for(const a of d.handoff.pilot_summaries)for(const [role,rows] of Object.entries(a.domain_rows)){
        assert.equal(a.scopes[role].frames,rows.knee_below_140.frames+rows.knee_at_140.frames);
      }
      if(d.handoff.actor_version==='v3.2'){
        assert.match(content(p.get('pilot-summary')),/v3 → v3.2/);
        assert.match(content(p.get('pilot-summary')),/v3.1 → v3.2/);
        assert.equal(d.handoff.pilot_summaries.filter(a=>a.projection_mode==='reused_v3_1').length,11);
        assert.equal(d.handoff.pilot_summaries.filter(a=>a.projection_mode==='rerun').length,5);
        for(const a of d.handoff.pilot_summaries){
          const count=Object.values(a.scopes).reduce((n,s)=>n+s.frames,0);
          assert.equal(count,a.dynamics.defined_frames+a.dynamics.undefined_frames);
          for(const [role,old] of Object.entries(a.comparison_v3_1))assert.equal(old.frames,a.scopes[role].frames);
          if(a.projection_mode==='reused_v3_1')assert.equal(a.source_events.v3_1,a.source_events.v3_2);
        }
        assert.match(content(p.get('pilot-summary')),/生产投影零重算/);
        assert.match(content(p.get('pilot-summary')),/不同版本点集可能不同/);
      }
      if(d.handoff.actor_version==='v3.3'){
        assert.match(content(p.get('pilot-summary')),/v3 → v3.3/);
        assert.match(content(p.get('pilot-summary')),/v3.1 → v3.3/);
        assert.equal(d.handoff.pilot_summaries.filter(a=>a.projection_mode==='reused_v3_1').length,11);
        assert.equal(d.handoff.pilot_summaries.filter(a=>a.projection_mode==='rerun').length,5);
        for(const a of d.handoff.pilot_summaries){
          const count=Object.values(a.scopes).reduce((n,s)=>n+s.frames,0);
          assert.equal(count,a.dynamics.defined_frames+a.dynamics.undefined_frames);
          for(const [role,old] of Object.entries(a.comparison_v3_1))assert.equal(old.frames,a.scopes[role].frames);
          if(a.projection_mode==='reused_v3_1')assert.equal(a.source_events.v3_1,a.source_events.v3_3);
        }
        assert.match(content(p.get('pilot-summary')),/v3.2 → v3.3/);
        assert.match(content(p.get('pilot-summary')),/仅整人全遮挡切换/);
        assert.match(content(p.get('pilot-summary')),/生产投影零重算/);
        assert.match(content(p.get('pilot-summary')),/不同版本点集可能不同/);
      }
      if(d.handoff.actor_version==='v3.1'){
        assert.match(content(p.get('pilot-summary')),/v3 → v3.1/);
        assert.match(content(p.get('pilot-summary')),/v3原差分.*源段内.*未定义.*全部原始帧保留/);
        for(const a of d.handoff.pilot_summaries){
          const count=Object.values(a.scopes).reduce((n,s)=>n+s.frames,0);
          assert.equal(count,a.dynamics.defined_frames+a.dynamics.undefined_frames);
          for(const [role,old] of Object.entries(a.comparison_v3))assert.equal(old.frames,a.scopes[role].frames);
        }
      }
    }else{
      assert.equal(d.handoff.actors.filter(a=>a.target_model_ready).length,2);
      assert.equal(d.handoff.actors.filter(a=>a.target_reason==='target_not_ready').length,14);
      assert.match(p.get('handoff-summary').textContent,/2\/16 Dev.*2\/25/);
      assert.equal(p.get('pilot-summary').children.length,2);
    }
    if(d.handoff.actor_version==='v2'){
      assert.match(content(p.get('pilot-summary')),/domain_bound_limited/);
      assert.match(content(p.get('pilot-summary')),/In-Domain/);
      assert.match(content(p.get('pilot-summary')),/v1_split_readout.*v2_frames_24.*v2_frames_120/);
      assert.match(content(p.get('pilot-summary')),/独立几何通道.*不授予稀疏轴向旋转/);
      for(const a of d.handoff.pilot_summaries)for(const rows of Object.values(a.domain_rows)){
        assert.equal(rows.all.frames,rows['In-Domain'].frames+rows.domain_bound_limited.frames);
      }
    }
    const index=d.sources.findIndex(s=>s.id==='andy_optical');
    p.get('sources').children[index].children[0].children[0].onclick();
    assert.equal(p.get('actors').children.length,13);
    assert.match(content(p.get('actors')),/retained_A_FAIL.*source_excluded/);
    assert.equal(d.A_qualified,false);assert.equal(d.k2_0_allowed,false);
    assert.equal(p.get('baselines').children.length,8);
    p.intervals.get(30000)();await settled();
    assert.equal(p.get('actors').children.length,13);
    assert.equal(p.get('network').textContent,'已读取最新证据');
    return;
  }
  assert.equal(p.get('actors').children.filter(e=>content(e).includes('运动学表征与已声明 ROM 绑定通过')).length,16);
  const index=d.sources.findIndex(s=>s.id==='andy_optical');
  p.get('sources').children[index].children[0].children[0].onclick();
  assert.equal(p.get('actors').children.length,13);
  for(const [i,a] of d.sources[index].actors.entries()){
    const card=p.get('actors').children[i],text=content(card),all=a.articulated_optical.all_records;
    const expected=a.actor_id==='andy/5319'&&a.articulated_optical.scoped_acceptance?14:15;
    assert.equal(all.motions,expected);
    assert.ok(text.includes(`全 ${expected} 条：P95 ${(all.fit_errors_m.p95*1000).toFixed(3)} mm`));
    assert.ok(text.includes(all.fit_errors_m.n.toLocaleString()));
    assert.ok(text.includes(a.evidence.sha256.slice(0,12)));
    assert.equal(card.children.find(e=>e.href===a.evidence.url).target,'_blank');
  }
  if(d.sources[index].actors.some(a=>a.articulated_optical.scoped_acceptance)){
    const s=d.sources[index];assert.equal(s.counts.registered,13);assert.equal(s.counts.retained,10);
    assert.equal(s.counts.excluded,3);assert.equal(s.motions.original,195);assert.equal(s.motions.kept,149);
    assert.equal(s.actors.filter(a=>a.current_stage.state==='passed_scoped').length,9);
    const getCard=id=>p.get('actors').children[s.actors.findIndex(a=>a.actor_id===id)];
    assert.match(content(getCard('andy/5124')),/FAIL/);
    assert.doesNotMatch(content(getCard('andy/5124')),/限定范围光学 A 证书通过/);
    assert.match(content(getCard('andy/5319')),/保留非标定 12 条/);
    assert.match(content(getCard('andy/5319')),/原15条历史统计/);
    assert.match(content(getCard('andy/5319')),/S2T2/);
    assert.match(content(getCard('andy/5319')),/LThigh P95 30\.180 mm/);
    assert.doesNotMatch(content(getCard('andy/5319')),/工程阈值待实际分布/);
    assert.equal(d.A_qualified,false);assert.equal(d.k2_0_allowed,false);
  }
  p.intervals.get(30000)();await settled();
  assert.equal(p.get('actors').children.length,13);
  assert.equal(p.get('network').textContent,'已读取最新证据');
});

test('v3 displays sixteen ready targets with separate residual dynamics alarms and clears on evidence failure',async()=>{
  const d=structuredClone(fixture);d.handoff={status:'development_pilot',actor_version:'v3',development_count:16,
    heldout_sealed_count:9,target_ready_count:16,source_admitted_count:25,baseline_scoped_passed:8,pilot_summaries:[{
      actor_id:'andy/2274',version:'v3',scopes:{},jumps:{validation:{over_5deg_pairs:3,adjacent_pairs:100,maximum_deg:12}},
      dynamics:{samples:51,linear_peak_N:14000,rotation_peak_Nm:3100,alarm_motions:['S1T2']},evidence:{url:'/evidence/summary',label:'audit'}}]};
  let failed=false;const p=page(async()=>failed?{ok:false,status:503}:{ok:true,json:async()=>structuredClone(d)});
  await settled();assert.match(p.get('handoff-summary').textContent,/v3.*16\/16 Dev.*16\/25/);
  assert.match(p.get('handoff-summary').textContent,/已做原生残余逆动力学抽检.*未授予力学资格/);
  const text=e=>e.textContent+' '+e.children.map(text).join(' ');
  assert.match(text(p.get('pilot-summary')),/14\.000 kN.*告警动作 1条/);
  assert.equal(p.intervals.has(30000),true);assert.equal(p.get('k2').textContent,'尚未启动');
  failed=true;p.intervals.get(30000)();await settled();assert.equal(p.get('pilot-summary').children.length,0);
  assert.match(p.get('handoff-summary').textContent,/均关闭/);
});

test('v3.1 keeps undefined derivatives and frozen v3 force comparison visible',async()=>{
  const d=structuredClone(fixture);d.handoff={status:'development_pilot',actor_version:'v3.1',development_count:16,
    heldout_sealed_count:9,target_ready_count:16,source_admitted_count:25,baseline_scoped_passed:8,pilot_summaries:[{
      actor_id:'andy/2274',version:'v3.1',scopes:{},jumps:{validation:{over_5deg_pairs:2,adjacent_pairs:50,maximum_deg:8}},
      dynamics:{samples:9,linear_peak_N:12000,rotation_peak_Nm:200,alarm_motions:['S1T2'],source_segments_only:true,
        old_v3_alarm_motions:8,defined_frames:95,undefined_frames:5,unassessable_motions:1},
      evidence:{url:'/evidence/summary',label:'audit'}}]};
  let failed=false;const p=page(async()=>failed?{ok:false,status:503}:{ok:true,json:async()=>structuredClone(d)});
  await settled();const text=e=>e.textContent+' '+e.children.map(text).join(' ');
  assert.match(p.get('handoff-summary').textContent,/v3\.1.*16\/16 Dev/);
  assert.match(text(p.get('pilot-summary')),/v3原差分 8.*源段内 1/);
  assert.match(text(p.get('pilot-summary')),/已定义 95帧 \/ 未定义 5帧.*未定义动作 1条/);
  assert.match(text(p.get('pilot-summary')),/源连续段内相邻坐标/);
  d.handoff.pilot_summaries[0].dynamics.linear_peak_N=null;
  d.handoff.pilot_summaries[0].dynamics.rotation_peak_Nm=null;
  p.intervals.get(30000)();await settled();
  assert.match(text(p.get('pilot-summary')),/根力峰值 未定义.*转动力矩峰值 未定义/);
  assert.doesNotMatch(text(p.get('pilot-summary')),/根力峰值 0\.000/);
  failed=true;p.intervals.get(30000)();await settled();assert.equal(p.get('pilot-summary').children.length,0);
  assert.match(p.get('handoff-summary').textContent,/均关闭/);
});


test('v3.2 labels immutable BVH reuse and narrowed Andy breaks, and clears readiness on failure',async()=>{
  const d=structuredClone(fixture);const base={version:'v3.2',scopes:{},source_events:{v3_1:3215,v3_2:65},evidence:{url:'/evidence/summary',label:'audit'}};
  d.handoff={status:'development_pilot',actor_version:'v3.2',development_count:16,heldout_sealed_count:9,target_ready_count:16,
    source_admitted_count:25,baseline_scoped_passed:8,pilot_summaries:[{...base,actor_id:'bvh/test',projection_mode:'reused_v3_1',source_events:{v3_1:79,v3_2:79}},
      {...base,actor_id:'andy/2274',projection_mode:'rerun'}]};
  let failed=false;const p=page(async()=>failed?{ok:false,status:503}:{ok:true,json:async()=>structuredClone(d)});await settled();
  const text=e=>e.textContent+' '+e.children.map(text).join(' ');
  assert.match(text(p.get('pilot-summary')),/生产投影零重算.*源断口 79 → 79/);
  assert.match(text(p.get('pilot-summary')),/Andy全帧重新投影.*源断口 3215 → 65/);
  assert.match(text(p.get('pilot-summary')),/外周掩码变化不单独重置全身/);
  assert.match(p.get('handoff-summary').textContent,/v3.2.*16\/16 Dev/);
  failed=true;p.intervals.get(30000)();await settled();assert.equal(p.get('pilot-summary').children.length,0);
  assert.match(p.get('handoff-summary').textContent,/均关闭/);
});

test('v3.3 shows blackout-only breaks and preserves failure clearing',async()=>{
  const d=structuredClone(fixture);
  d.handoff={status:'development_pilot',actor_version:'v3.3',development_count:16,heldout_sealed_count:9,target_ready_count:16,
    source_admitted_count:25,baseline_scoped_passed:8,pilot_summaries:[{
      actor_id:'andy/5521',version:'v3.3',projection_mode:'rerun',scopes:{},
      source_events:{v3_1:2662,v3_2:328,v3_3:1},evidence:{url:'/evidence/summary',label:'audit'}}]};
  let failed=false;const p=page(async()=>failed?{ok:false,status:503}:{ok:true,json:async()=>structuredClone(d)});await settled();
  const text=e=>e.textContent+' '+e.children.map(text).join(' ');
  assert.match(text(p.get('pilot-summary')),/源断口 v3.1 \/ v3.2 \/ v3.3 2662 \/ 328 \/ 1/);
  assert.match(text(p.get('pilot-summary')),/仅整人全遮挡切换.*Pelvis单段闪烁保留连续/);
  assert.match(p.get('handoff-summary').textContent,/v3.3.*16\/16 Dev/);
  failed=true;p.intervals.get(30000)();await settled();assert.equal(p.get('pilot-summary').children.length,0);
  assert.match(p.get('handoff-summary').textContent,/均关闭/);
});


test('unified scoped A cards retain failures and never grant K readiness',async()=>{
  const d=structuredClone(fixture);d.unified_phase_a={status:'verified_scoped_only'};
  d.handoff={status:'development_pilot',actor_version:'v3.3',development_count:16,heldout_sealed_count:9,
    target_ready_count:16,source_admitted_count:25,baseline_scoped_passed:8,pilot_summaries:[]};
  d.sources[0]={...d.sources[0],id:'opencap_optical',title:'OpenCap',eligibility_summary:'scoped A 6/7 PASS · 1 FAIL · 3 除名',
    actors:[{actor_id:'opencap/subject11',admission:'admit',admission_label:'scoped A PASS',mapping:'osim',A_status:'not_certified',
      numeric_passed:true,k2_0_scoped_allowed:false,target_model_ready:false,handoff_reason:'no_K_target_or_projection_adapter_registered',
      phase_a:{status:'PASS',scopes:{retained_all:{motions:16,frames:7688,fit_errors_m:{p50:.00479,rms:.00875,p95:.01698},converged_fraction:.99987}},
        quarantined_motions:['squatsAsym1'],evidence:[{url:'/evidence/scoped',label:'SHA certificate'}]},issues:['subject2 FAIL；3 除名']} ]};
  let failed=false;const p=page(async()=>failed?{ok:false,status:503}:{ok:true,json:async()=>structuredClone(d)});await settled();
  const text=e=>e.textContent+' '+e.children.map(text).join(' ');
  assert.match(text(p.get('sources')),/6\/7 PASS.*1 FAIL.*3 除名/);
  assert.match(text(p.get('actors')),/限定范围 Phase A：PASS.*全局 A\/K\/惯性\/力学资格均为 false/);
  assert.match(text(p.get('actors')),/8.750 mm/);assert.match(text(p.get('actors')),/squatsAsym1/);
  assert.match(text(p.get('actors')),/K2.0 来源拒绝/);
  failed=true;p.intervals.get(30000)();await settled();
  assert.doesNotMatch(text(p.get('sources')),/6\/7 PASS/);assert.doesNotMatch(text(p.get('actors')),/scoped A PASS|限定范围 Phase A：PASS|数值子项通过/);
  assert.match(text(p.get('sources')),/scoped A 关闭/);
  failed=false;p.get('refresh').onclick();await settled();assert.match(text(p.get('sources')),/6\/7 PASS/);
});

test('actual unified HTTP snapshot has three validated Phase A scopes and sealed K roster',{skip:!process.env.DASHBOARD_SNAPSHOT},async()=>{
  const d=JSON.parse(fs.readFileSync(process.env.DASHBOARD_SNAPSHOT,'utf8'));
  assert.equal(d.handoff.actor_version,'v3.3');assert.equal(d.handoff.target_ready_count,16);
  assert.equal(d.handoff.heldout_sealed_count,9);assert.equal(d.handoff.baseline_scoped_passed,8);
  for(const [id,pass,total] of [['opencap_optical',6,7],['han_optical',7,7],['grand_challenge_optical',5,6]]){
    const s=d.sources.find(s=>s.id===id);assert.equal(s.counts.admitted,pass);assert.equal(s.counts.numeric_evaluated,total);
    assert.equal(s.actors.filter(a=>a.phase_a?.status==='PASS').length,pass);
    assert.ok(s.actors.every(a=>!a.target_model_ready&&!a.k2_0_scoped_allowed));
    assert.ok(s.evidence.every(e=>e.url.startsWith('/evidence/')&&e.sha256.length===64));
  }
  const han=d.sources.find(s=>s.id==='han_optical');assert.equal(han.actors.filter(a=>a.phase_a.partition==='KX-test').length,3);
  const gc=d.sources.find(s=>s.id==='grand_challenge_optical');assert.match(gc.detail,/172.*136/);assert.match(gc.remaining,/184.*DM.*unqualified/);
  for(const f of ['A_qualified','k2_0_allowed','inertia_verified','force_eligible'])assert.equal(d[f],false);
  const p=page(async()=>({ok:true,json:async()=>structuredClone(d)}));await settled();
  assert.match(p.get('handoff-summary').textContent,/16\/16 Dev/);
});

// KX1 extends the existing 21 assertions; the old fixtures/expectations remain.
function freezeFixture(){
 const d=structuredClone(fixture);
 d.full_chain_freeze={verified:true,KX1:'COMPLETE',KX2:'SEALED · 0 READS',seal_scope:'KX1 本轮',
  stages:[{label:'S8 足底高度 3.93 mm / 位置 8.33 mm',commit:'45aff891'}],
  metrics:[{id:'sole_height',value:3.9338,unit:'mm',scope:'4 actors; standing foot height'}],
  claims:{load:{wording:'基于标准 Rajagopal2023 模型的 evalkit 代理测得量',limits:['不是个人真实负荷资格']},
   physics:{wording:'双实验室真人测力台',limits:['双支撑六维零空间'],PHC_UHC:{reason:'碰撞几何与惯量是模拟器假设'}}},
  evidence:[{url:'/evidence/freeze',label:'SHA freeze',sha256:'abc'}]};return d;
}
const allText=e=>e.textContent+' '+e.children.map(allText).join(' ');
test('KX1 renders scoped chain, pending seal and locked proxy wording',async()=>{
 const d=freezeFixture(),p=page(async()=>({ok:true,json:async()=>structuredClone(d)}));await settled();
 assert.match(p.get('full-chain-status').textContent,/COMPLETE.*SEALED · 0 READS.*force_eligible=false/);
 assert.match(allText(p.get('full-chain-stages')),/3.93 mm \/ 位置 8.33 mm/);
 assert.match(allText(p.get('full-chain-claims')),/Rajagopal2023.*代理测得量/);
 assert.match(allText(p.get('full-chain-claims')),/PHC\/UHC 已移出人体物理裁判路线/);
});
test('KX1 failed refresh revokes checkmarks, zero-read claim and evidence links',async()=>{
 const d=freezeFixture();let fail=false;const p=page(async()=>fail?{ok:false,status:503}:{ok:true,json:async()=>structuredClone(d)});await settled();
 fail=true;await p.get('refresh').onclick();await settled();
 assert.match(p.get('full-chain-status').textContent,/证据不可核验.*授权仍关闭.*计数未知/);
 assert.doesNotMatch(p.get('full-chain-status').textContent,/0 READS|COMPLETE/);
 assert.equal(p.get('gate').textContent,'证据未知');assert.match(allText(p.get('sources')),/证据不可读/);
 for(const id of ['stages','metrics','claims','evidence'])assert.equal(p.get('full-chain-'+id).children.length,0);
 fail=false;await p.get('refresh').onclick();await settled();assert.match(p.get('full-chain-status').textContent,/SEALED · 0 READS/);
});
test('KX1 evidence links stay registered and metrics carry denominator scope',async()=>{
 const p=page(async()=>({ok:true,json:async()=>freezeFixture()}));await settled();
 assert.equal(p.get('full-chain-evidence').children[0].href,'/evidence/freeze');
 assert.match(allText(p.get('full-chain-metrics')),/3.9338 mm.*4 actors; standing foot height/);
});
test('legacy snapshots do not inherit stale KX1 qualifications',async()=>{
 let current=freezeFixture();const p=page(async()=>({ok:true,json:async()=>structuredClone(current)}));await settled();
 current=fixture;await p.get('refresh').onclick();await settled();
 assert.equal(p.get('full-chain-status').textContent,'未载入 v2 冻结证据');
 assert.equal(p.get('full-chain-stages').children.length,0);
});
