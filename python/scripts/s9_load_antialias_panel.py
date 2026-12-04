"""Queue corrected measured-GRF branches after the original two-worker panel."""
import subprocess,time
from motiogen.evalkit.alignment.s9_load_access import ROOT,OUT,read,write,asset


def main():
    while not (OUT/'panel_execution.json').exists():time.sleep(2)
    original=read(OUT/'panel_execution.json');remaining=sorted(original['rows'],key=lambda r:(r['competition'],r['trial']));active={};rows=[];begin=time.monotonic()
    while remaining or active:
        for key,(process,row,handle,log) in list(active.items()):
            if process.poll() is None:continue
            handle.close();result=OUT/'aa_gauge_v2'/row['competition']/row['trial']/'result.json'
            item={k:v for k,v in row.items() if k not in ('result','log','status','exit_code')}
            item.update(status='antialias_completed' if process.returncode==0 else 'antialias_failed',source_result=row['result'],exit_code=process.returncode,log=asset(log))
            if result.exists():item['result']=asset(result)
            rows.append(item);del active[key];print('AA panel',key,item['status'],flush=True)
        while remaining and len(active)<2:
            row=remaining.pop(0)
            if 'result' not in row:raise RuntimeError('original_panel_branch_receipt_missing')
            key=row['competition']+'/'+row['trial'];log=OUT/'logs'/('aa_panel_'+key.replace('/','_')+'.log');handle=log.open('x')
            process=subprocess.Popen(['bash',str(ROOT/'scripts/run_s9_load.sh'),str(ROOT/'python/scripts/s9_load_antialias.py'),'--competition',row['competition'],'--trial',row['trial'],'--source-result',row['result']['path']],stdout=handle,stderr=subprocess.STDOUT)
            active[key]=(process,row,handle,log);print('AA START',key,flush=True)
        if remaining or active:time.sleep(2)
    write(OUT/'panel_execution_aa.json',dict(rows=rows,elapsed_seconds=time.monotonic()-begin,workers=2,original_execution=asset(OUT/'panel_execution.json'),
        no_sample_replacements=True,budget_extension_user_authorized=True,reused_kinematics_native_demand_and_J_L=True))


if __name__=='__main__':main()
