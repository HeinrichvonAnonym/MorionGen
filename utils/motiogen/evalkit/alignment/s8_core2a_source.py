"""Optical predictor inputs are separate from measured-force eligibility."""
import numpy as np
from .s8_core1_source import optical_air


def nonflat(action):
    return action in ('step','chair','dog')


def prediction_geometry(foot_points,template):
    """Only optical points/template; no force, plate owner or force-based code."""
    n=len(foot_points);polygons=[];contact=[];valid=[];clearance=[]
    for side,s in enumerate(('l','r')):
        fit=optical_air(foot_points[:,side],template['feet'][s])
        vertices=np.asarray(template['feet'][s]['vertices_m'])[8:]
        poly=np.einsum('nij,kj->nki',fit['rotation'],vertices)+fit['origin'][:,None]
        clearance.append(poly[:,:,1].min(1));contact.append(fit['valid']&(clearance[-1]<=.02))
        valid.append(fit['valid']);polygons.append(poly)
    return dict(polygons=np.stack(polygons,1),active=np.stack(contact,1),
                valid=np.stack(valid,1).all(1),clearance=np.stack(clearance,1))
