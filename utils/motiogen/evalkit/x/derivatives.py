"""Physical-time polynomial finite differences; no filter or time-shift search."""
import math
import numpy as np

from .wrench import clock


def differentiate(values,times,order=1):
    times=clock(times);values=np.asarray(values,float)
    if len(times)<5 or order not in (1,2) or len(values)!=len(times) or not np.isfinite(values).all():
        raise ValueError('Five physical samples and finite values required for derivative order 1/2')
    result=np.empty_like(values)
    for i in range(len(times)):
        start=min(max(i-2,0),len(times)-5);indices=np.arange(start,start+5)
        delta=times[indices]-times[i];scale=np.max(np.abs(delta));z=delta/scale
        powers=z[None,:]**np.arange(5)[:,None];rhs=np.zeros(5);rhs[order]=math.factorial(order)
        weights=np.linalg.solve(powers,rhs)/scale**order
        # Removing the center value avoids large constant-position cancellation.
        result[i]=np.tensordot(weights,values[indices]-values[i],axes=(0,0))
    return result
