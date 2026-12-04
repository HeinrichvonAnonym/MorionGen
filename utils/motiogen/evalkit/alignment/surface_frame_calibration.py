"""One calibrated surface-to-body gauge; no body or joint parameter is fitted.

R(t,m) and p(t,m) are independent source body observations. Optical surface
coordinates x(t,m) satisfy R.T @ (C @ x + d - p) = fixed local site l(m).
Eliminate l analytically using equal recording weights, then solve only C,d.
The resulting six calibration parameters never become K degrees of freedom.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def rotation_jacobian(vector):
    v=np.asarray(vector);angle=np.linalg.norm(v)
    def skew(x):return np.array([[0,-x[2],x[1]],[x[2],0,-x[0]],[-x[1],x[0],0]])
    cross=skew(v)
    a=.5-angle**2/24+angle**4/720 if angle<1e-4 else (1-np.cos(angle))/angle**2
    b=1/6-angle**2/120+angle**4/5040 if angle<1e-4 else (angle-np.sin(angle))/angle**3
    right=np.eye(3)-a*cross+b*cross@cross;rotation=Rotation.from_rotvec(v).as_matrix()
    return np.column_stack([(rotation@skew(right[:,i])).ravel() for i in range(3)])


def calibrate_surface_frame(records, initial, solver):
    if len(records)!=2:
        raise ValueError('Preserve both registered calibration recordings')
    markers=records[0]['surface_points'].shape[1]
    hessian=np.zeros((12,12));linear=np.zeros(12);site_means=[];counts=[];constant=0.;raw_energy=0.
    for marker in range(markers):
        blocks=[];site_counts=[]
        for record in records:
            valid=record['valid'][:,marker];site_counts.append(int(valid.sum()))
            if not valid.any():continue
            x=record['surface_points'][valid,marker]
            r=record['site_rotations'][valid,marker]
            p=record['site_origins'][valid,marker]
            design=np.concatenate((np.einsum('tki,tl->tikl',r,x).reshape(-1,3,9),r.swapaxes(1,2)),axis=-1)
            value=np.einsum('tji,tj->ti',r,p)
            blocks.append((design,value))
        if not blocks:
            raise ValueError('Required optical site absent from both registered calibration recordings')
        anchor_a,anchor_b=blocks[0][0][0],blocks[0][1][0]
        mean_a=anchor_a+sum((a-anchor_a).mean(0) for a,b in blocks)/len(blocks)
        mean_b=anchor_b+sum((b-anchor_b).mean(0) for a,b in blocks)/len(blocks)
        # Center before forming normal products to avoid cancellation of means.
        for a,b in blocks:
            weight=1/(len(blocks)*len(a));raw_energy+=weight*np.sum(a*a)
            a=a-mean_a;b=b-mean_b
            hessian+=weight*np.einsum('tik,til->kl',a,a)
            linear+=weight*np.einsum('tik,ti->k',a,b)
            constant+=weight*np.sum(b*b)
        site_means.append((mean_a,mean_b));counts.append(site_counts)
    eigen,basis=np.linalg.eigh((hessian+hessian.T)/2)
    threshold=max(hessian.shape)*np.finfo(float).eps*raw_energy
    if eigen[0] < -threshold:raise ValueError('Calibration normal matrix is not positive semidefinite')
    keep=eigen>threshold;root=np.sqrt(eigen[keep])[:,None]*basis[:,keep].T
    target=(basis[:,keep].T@linear)/np.sqrt(eigen[keep])
    def vector(parameters):
        return np.r_[Rotation.from_rotvec(parameters[:3]).as_matrix().ravel(),parameters[3:]]
    def residual(parameters):return root@vector(parameters)-target
    def jacobian(parameters):
        derivative=np.zeros((12,6));derivative[:9,:3]=rotation_jacobian(parameters[:3]);derivative[9:,3:]=np.eye(3)
        return root@derivative
    start=np.r_[Rotation.from_matrix(initial[:3,:3]).as_rotvec(),initial[:3,3]]
    if keep.sum()<6:raise ValueError('Fixed surface calibration is unidentifiable from registered motion')
    result=least_squares(residual,start,jac=jacobian,method='trf',**solver)
    singular=np.linalg.svd(result.jac,compute_uv=False)
    rank=int(np.sum(singular>max(result.jac.shape)*np.finfo(float).eps*singular[0]))
    if not result.success or rank!=6:
        raise ValueError(f'Fixed surface calibration failed or is unidentifiable: success={result.success}, rank={rank}')
    solution=vector(result.x);mapping=np.eye(4)
    mapping[:3,:3]=solution[:9].reshape(3,3);mapping[:3,3]=solution[9:]
    local=np.asarray([a@solution-b for a,b in site_means])
    return mapping,local,{'status':'calibrated_not_measurement_certified','solver_success':bool(result.success),
        'evaluations':int(result.nfev),'optimality':float(result.optimality),'numerical_parameter_rank':rank,
        'parameter_singular_values':singular.tolist(),'normal_rank':int(keep.sum()),
        'calibration_cost_m2':float(solution@hessian@solution-2*linear@solution+constant),
        'valid_counts_by_site_and_record':counts,'site_records_observed':[sum(n>0 for n in c) for c in counts],
        'weighting':'Equal registered recording means per observed site; absent records have zero observations, not imputed points',
        'single_record_sites_are_not_multi_record_evidence':True,'validation_used_to_fit':False,
        'joint_parameters_changed':False,'K_degrees_of_freedom_added':0,'A_qualified':False}


def apply_surface_frame(record,mapping):
    point=np.einsum('ij,tmj->tmi',mapping[:3,:3],record['surface_points'])+mapping[None,None,:3,3]
    local=np.einsum('tmji,tmj->tmi',record['site_rotations'],point-record['site_origins'])
    local[~record['valid']]=np.nan
    return local
