"""Post-run immutable source/model hashes; actor check precedes every source."""
from motiogen.evalkit.alignment.kx2b_access import ROOT,OUT,ACTORS,read,write,asset,verify,grant,require_actor
from motiogen.evalkit.alignment.kx2b_sources import grant_refs
from motiogen.evalkit.alignment.kx2b_runtime import FORCE
from motiogen.evalkit.alignment.core.kx1_freeze import verify_manifest
from kx1_freeze import reader,git_bytes

def main():
    seen={};reg=read(OUT/'registration.json')
    for actor in ACTORS:
        require_actor(actor);a=next(x for x in reg['actors'] if x['actor_id']==actor);grant_refs(actor,a)
        refs=[]
        for k in ('model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets','source_validation','certificate'):refs.append(a[k])
        for row in a['motions']:
            r=read(row['record']);grant_refs(actor,r);refs.extend([row['record'],row['observability_mask'],r['states']])
        for row in read(FORCE/'registration.json')['records']:
            if row['actor_id']==actor:grant(actor,row['source']);refs.append(row['source'])
        freeze=read(read(OUT/actor.replace('/','__')/'selected_freeze.json'));refs.extend(freeze['immutable_assets'])
        derived=next(read(r) for r in read(FORCE/'model_registry.json')['actors'] if read(r)['actor_id']==actor)
        refs.append(derived['model'])
        for ref in refs:
            verify(ref);seen[ref['path']]=ref
    proof=verify_manifest(read(ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json'),reader,git_bytes)
    write(OUT/'postrun_input_verification.json',dict(verified_inputs=len(seen),inputs=list(seen.values()),frozen=proof,changed_inputs=0))
    print('unchanged source/model assets',len(seen),'frozen bindings',proof['verified_assets'],flush=True)

if __name__=='__main__':main()
