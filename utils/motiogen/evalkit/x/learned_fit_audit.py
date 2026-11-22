"""Training/held-out representation error for already fitted priors, not acceptance."""
from pathlib import Path
import numpy as np
from .common import save_json,sha256
from .learned_data import load_record
from .learned_prior import RidgePrior


def run(records_root,cv_root,output):
    records_root,cv_root,output=map(Path,(records_root,cv_root,output))
    if output.exists():raise FileExistsError('Preserve training-generalization diagnostics')
    output.mkdir(parents=True)
    records=[load_record(p.parent)for p in sorted(records_root.glob('*/record.json'))]
    results=[]
    for folder in sorted(cv_root.glob('s???')):
        subject=folder.name
        for path in sorted(folder.glob('model_*.npz')):
            model=RidgePrior.load(path);train=[r for r in records if r['subject']!=subject];test=[r for r in records if r['subject']==subject]
            if set(model.metadata['training_original_ids'])!={r['original_id']for r in train} or subject in model.metadata['training_subjects']:
                raise ValueError('Saved model does not match its subject-held-out training fold')
            def errors(rows):
                force=[];moment=[];cost=[]
                for row in rows:
                    delta=model.predict(row['features'])-row['targets'];a=delta.reshape(-1,2,6);w=row['weights']
                    force.append(np.sum(w[:,None]*np.sum(a[:,:,:3]**2,axis=-1),axis=0))
                    moment.append(np.sum(w[:,None]*np.sum(a[:,:,3:]**2,axis=-1),axis=0))
                    cost.append(float(w@np.sum((delta@model.whitener.T)**2,axis=1)))
                return dict(per_foot_force_vector_rmse_bw=np.sqrt(np.mean(force,axis=0)).tolist(),
                            per_foot_fixed_reference_moment_vector_rmse_bwh=np.sqrt(np.mean(moment,axis=0)).tolist(),
                            training_metric_mean_squared_error=float(np.mean(cost)),originals=len(rows))
            z=np.concatenate([(r['features']-model.mean)/model.scale for r in train]);w=np.concatenate([r['weights']/len(train)for r in train])
            eig=np.maximum(np.linalg.eigvalsh(z.T@(w[:,None]*z)),0);ridge=model.metadata['ridge']
            results.append(dict(held_out_subject=subject,ridge=ridge,model_sha256=sha256(path),training=errors(train),held_out=errors(test),
                                affine_parameter_count=int(model.coefficients.size+model.intercept.size),
                                ridge_feature_effective_degrees_of_freedom=float(1+np.sum(eig/(eig+ridge)))))
    result=dict(role='already-fitted training-versus-held-out representation diagnostic; no new fit or parameter selection',
                representation='250 Hz pelvis-axis F/BW and contact-reference M/BWh versus 2000→250 Hz antialias labels; no 20 Hz scoring filter',
                not_acceptance_metrics=True,not_independent_frame_sample_count=True,results=results,method_selected=False)
    save_json(output/'audit.json',result)
    return result
