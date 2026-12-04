"""Signed transport of already approved scalar ranges to a declared prior.

This does not grant the multivariate shoulder/hip ROM set. In particular, a
native coordinate box is not a substitute for those approved sets.
"""
import json
import numpy as np
from .artifacts import asset
from ..rom.gold import Rig


def check(template,cfg):
    binding=cfg['scalar_ROM_binding'];contract=json.load(open(binding['contract']))
    native=Rig(template,{});reference=Rig(contract['provenance']['file'],{})
    rows=[]
    for target,spec in binding['coordinates'].items():
        source=spec['reference_coordinate'];sign=spec['sign']
        a=np.asarray(native.coordinate_effect(target,'r'));b=np.asarray(reference.coordinate_effect(source,'r'))
        # The source assets serialize these scalar axes to different decimal precision.
        # This is a sign/axis transport diagnostic, not an A anatomical tolerance.
        cosine=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
        if sign not in (-1,1) or sign*cosine<1-binding['maximum_axis_cosine_error']:
            raise ValueError('Declared scalar ROM axis/sign mismatch: '+target)
        expected=sorted(sign*v for v in contract['coordinates'][source]['range_deg'])
        actual=cfg['coordinate_ranges_deg'][target]
        if not np.allclose(actual,expected,atol=1e-10,rtol=0):
            raise ValueError('Scalar ROM range was not transported with its verified sign: '+target)
        rows.append({'target_coordinate':target,'reference_coordinate':source,'sign':sign,
            'axis_cosine':cosine,'bound_deg':actual})
    return {'approved_contract':asset(binding['contract']),'reference_model':asset(contract['provenance']['file']),
        'prior_model':asset(template),'coordinates':rows,'scalar_transport_checked':True,
        'multivariate_gold_ROM_qualified':False,'ROM_expanded':False}
