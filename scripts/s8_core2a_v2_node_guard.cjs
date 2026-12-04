/* Narrow frontend fixture boundary, inherited by node --test child processes. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const {syncBuiltinESMExports} = require('node:module');
const root = '/home/heinrich/MorionGen-k2-handoff';
const out = '/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261129_s8_core2a_v2_han_xpred_and_propagation';
const files = [root+'/python/tests/test_alignment_dashboard_refresh.cjs',
  root+'/utils/motiogen/evalkit/alignment/dashboard.html', __filename];
function check(value, write=false) {
  if (typeof value === 'number') return;
  const raw = value instanceof URL ? value.pathname : String(value);
  if (/(?:^|[/_])s00[357](?:[/_.]|$)|Television_AssemblyPackaging|(?:Participant_|andy[/_]+)(541|5535|9266|9875|5124|909|2193|8524)(?:\D|$)|opencap|grouvel|grand_challenge|orthoload|\/laas/i.test(raw) || (raw.includes('5319') && raw.includes('S2T2')))
    throw new Error('X4.1 locked path rejected before resolution');
  const p = path.resolve(raw);
  if (p === '/dev/null' || p === out || p.startsWith(out+'/')) return;
  if (write || !files.some(f => f === p || f.startsWith(p+'/')))
    throw new Error('X4.1 frontend fixture boundary: '+p);
}
for (const stem of ['readFile','stat','lstat','readdir','access','exists','readlink','realpath']) {
  for (const name of [stem,stem+'Sync']) {
    const original=fs[name]; if (!original) continue;
    const wrapped=function(p,...args){check(p);return original.call(this,p,...args);};
    if (original.native) wrapped.native=function(p,...args){check(p);return original.native.call(this,p,...args);};
    fs[name]=wrapped;
  }
  if (fs.promises[stem]) {
    const original=fs.promises[stem];fs.promises[stem]=function(p,...args){check(p);return original.call(this,p,...args);};
  }
}
for (const name of ['open','openSync']) {
  const original=fs[name];fs[name]=function(p,flags,...args){
    check(p, typeof flags==='number' ? !!(flags&3) : /[wax+]/.test(flags));
    return original.call(this,p,flags,...args);
  };
}
const promiseOpen=fs.promises.open;
fs.promises.open=function(p,flags,...args){check(p,typeof flags==='number' ? !!(flags&3) : /[wax+]/.test(flags));return promiseOpen.call(this,p,flags,...args);};
for (const name of ['createReadStream','createWriteStream']) {
  const original=fs[name];fs[name]=function(p,...args){check(p,name==='createWriteStream');return original.call(this,p,...args);};
}
for (const stem of ['writeFile','appendFile','mkdir','rm','rmdir','unlink','chmod','truncate']) {
  for (const name of [stem,stem+'Sync']) {
    const original=fs[name];if(original) fs[name]=function(p,...args){check(p,true);return original.call(this,p,...args);};
  }
  if(fs.promises[stem]) {
    const original=fs.promises[stem];fs.promises[stem]=function(p,...args){check(p,true);return original.call(this,p,...args);};
  }
}
for (const stem of ['rename','copyFile','link','symlink']) {
  for(const name of [stem,stem+'Sync']) {
    const original=fs[name];if(original) fs[name]=function(a,b,...args){check(a,true);check(b,true);return original.call(this,a,b,...args);};
  }
}
syncBuiltinESMExports();
