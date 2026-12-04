"""Separate positive-demand offset effects from the explicit all-zero safety gate."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_v3_access import *
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import GRID,key
from s8_core2a_v3_predict import load_array


if __name__=='__main__':
    install_guard();reg=read(OUT/'registration.json');totals={}
    for source in reg['records']:
        actor=source['actor_id'];require_actor(actor)
        if source['motion_id'] not in reg['prediction_motions']:continue
        z=load_array(actor,source['native_arrays']);old=load_array(actor,source['v2_prediction_arrays'])
        result=read(OUT/actor.replace('/','__')/'prediction'/source['motion_id']/'result.json');new=load_array(actor,result['arrays'])
        mass,height=ANTHRO[actor];bw=mass*9.80665
        for region,part in (('positive_demand',z['required_lp10'][:,1]>0),('nonpositive_demand',z['required_lp10'][:,1]<=0)):
            valid=z['eligible']&part;required=z['required_lp10'][valid];com=z['COM'][valid]
            for family,weight in [('physics',0.),*GRID]:
                name=key(family,weight);row=totals.setdefault(region,{}).setdefault(name,dict(frames=0,force_change_energy=0.,changed_frames=0,
                    v2_force_energy=0.,v3_force_energy=0.,v2_balance_energy=0.,v3_balance_energy=0.))
                a=old[name+'_lp10'][valid];b=new[name+'_lp10'][valid]
                assert np.isfinite(a).all() and np.isfinite(b).all();row['frames']+=int(valid.sum())
                delta=(b-a)/np.r_[np.full(3,bw),np.full(3,bw*height)]
                row['force_change_energy']+=float(np.sum(delta[:,:,:3]**2)/2)
                row['changed_frames']+=int(np.sum(np.max(abs(delta),axis=(1,2))>1e-9))
                for version,w in (('v2',a),('v3',b)):
                    diff=required-w.sum(1);f=diff[:,:3]/bw;m=(diff[:,3:]-np.cross(com,diff[:,:3]))/(bw*height)
                    row[version+'_force_energy']+=float(np.sum(f*f))
                    row[version+'_balance_energy']+=float(np.sum(f*f)+np.sum(m*m))
    for group in totals.values():
        for row in group.values():
            n=row['frames'];row['foot_force_change_rms_bw']=float(np.sqrt(row.pop('force_change_energy')/n))
            for version in ('v2','v3'):
                row[version+'_force_rms_bw']=float(np.sqrt(row.pop(version+'_force_energy')/n))
                row[version+'_balance_objective_rms']=float(np.sqrt(row.pop(version+'_balance_energy')/n))
            row['force_rms_increment_bw']=row['v3_force_rms_bw']-row['v2_force_rms_bw']
            row['balance_objective_rms_increment']=row['v3_balance_objective_rms']-row['v2_balance_objective_rms']
    write(OUT/'balance_partition.json',dict(schema='s8-core2a-v3-balance-partition',regions=totals,prediction_reruns=0,
        note='Read-only paired v2/v3 predictions. Positive-demand effects include the original full-support temporal history; no refilter or temporal state reset. No acceptance threshold is fitted.',external_lock=True,**FLAGS))
    print('Positive-demand force RMS increments',{k:r['force_rms_increment_bw'] for k,r in totals['positive_demand'].items()},flush=True)
