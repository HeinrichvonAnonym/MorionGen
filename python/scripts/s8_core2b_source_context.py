"""Pin existing original-quality masks and historical clock metadata, no repairs."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2b_access import *


def main():
    reg=read(OUT/'registration.json');allowed={(r['actor_id'],r['motion']) for r in reg['records']}
    base=ROOT/'develop_logs/test_runs/20261127_han_opencap_prescreen/run_v1/opencap';rows=read(base/'records_index.json');out=[]
    for r in rows:
        if (r['actor'],r['motion']) not in allowed:continue
        require_subject(int(r['actor'].split('subject')[1]))
        ref={**r['evidence'],'path':r['evidence']['path'].replace('/home/heinrich/MorionGen-k5-actor-prior/',str(ROOT)+'/')}
        e=read(ref);m={**e['masks'],'path':e['masks']['path'].replace('/home/heinrich/MorionGen-k5-actor-prior/',str(ROOT)+'/')};verify(m)
        with np.load(m['path'],allow_pickle=False) as z:
            ns=z['names'].tolist();foot=[ns.index(n) for n in ('L_calc','L_toe','L_5meta','r_calc','r_toe','r_5meta')];pelvis=[ns.index(n) for n in ('r.ASIS','L.ASIS','r.PSIS','L.PSIS')]
            a=z['reasons'];out.append(dict(actor_id=r['actor'],motion=r['motion'],foot_flagged_frames=int((a[:,foot]!=0).any(1).sum()),pelvis_flagged_frames=int((a[:,pelvis]!=0).any(1).sum()),mask=m,evidence=ref))
    assert len(out)==94
    write(OUT/'original_masks_audit.json',out)
    p=DISK/'outputs/evalkit_x_20261122/opencap_source_baseline_merged_v159.json';d=read(p);selected=[]
    for r in d['results']:
        keys=[k for k in r if any(s in k.lower() for s in ('clock','failure','error'))]
        if keys:selected.append({'original_id':r['original_id'],**{k:r[k] for k in keys}})
    write(OUT/'historical_clock_metadata.json',dict(source=asset(p),rows=selected,metadata_only=True,no_historical_array_read=True))
    print('Pinned94 source masks; historical clock metadata only',flush=True)


if __name__=='__main__':main()
