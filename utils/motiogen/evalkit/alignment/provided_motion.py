"""Typed source coordinate tables, independent of any K or native SDK reader."""
from __future__ import annotations
import io
from decimal import Decimal
import numpy as np
import xml.etree.ElementTree as ET


def source_affine_couplers(path):
    """Read exact source couplers without fitting or modifying their drivers."""
    result=[]
    for c in ET.parse(path).getroot().iter('CoordinateCouplerConstraint'):
        if c.findtext('isEnforced','true').strip().lower()=='false':continue
        drivers=c.findtext('independent_coordinate_names','').split()
        coeff=c.findtext('coupled_coordinates_function/LinearFunction/coefficients','').split()
        if len(drivers)!=1 or len(coeff)!=2 or float(c.findtext('scale_factor','1'))!=1:
            raise ValueError('Source coupler requires an independently verified expansion')
        result.append((c.findtext('dependent_coordinate_name').strip(),drivers[0],*map(float,coeff)))
    return result


def native_oracle_aliases(payload):
    """Reversible names only: avoid Nimble's hard-coded patella exclusion.

    This is an oracle input, never the registered actor model. No geometry,
    function, coordinate, range, or constraint is changed.
    """
    aliases={f'patella_{s}':f'oracle_sesamoid_{s}' for s in ('r','l')}
    aliases.update({f'patellofemoral_{s}':f'oracle_pf_{s}' for s in ('r','l')})
    result=payload
    for before,after in aliases.items():
        if after.encode() in payload:raise ValueError('Oracle alias collides with source identifier')
        result=result.replace(before.encode(),after.encode())
    restored=result
    for before,after in aliases.items():restored=restored.replace(after.encode(),before.encode())
    if restored!=payload:raise ValueError('Oracle alias changed source model contents')
    return result,aliases


def read_coordinates(text, motion_types):
    lines=text.splitlines();end=next(i for i,s in enumerate(lines) if s.strip().lower()=='endheader')
    meta={s.split('=',1)[0].strip().lower():s.split('=',1)[1].strip() for s in lines[:end] if '=' in s and len(s.split('=',1)[0].split())==1}
    if meta.get('indegrees','').lower() not in ('yes','no'):raise ValueError('Explicit rotational unit declaration required')
    rows=[s for s in lines[end+1:] if s.strip()];names=rows[0].split()
    if not names or names[0]!='time' or len(set(names))!=len(names):raise ValueError('Unambiguous source time/coordinate columns required')
    data=np.loadtxt(io.StringIO('\n'.join(rows[1:])),ndmin=2)
    if data.shape[1]!=len(names) or not len(data) or not np.isfinite(data).all() or np.any(np.diff(data[:,0])<=0):raise ValueError('Invalid source coordinate clock/layout')
    for key,actual in (('nrows',len(data)),('ncolumns',len(names))):
        if key in meta and int(meta[key])!=actual:raise ValueError('Declared table dimensions differ')
    q=data[:,1:].copy()
    # One printed decimal unit is a conservative serialization error bound;
    # it is not a measurement uncertainty or a fitted residual tolerance.
    quantum=np.array([[float(Decimal(1).scaleb(Decimal(v).as_tuple().exponent))
                       for v in row.split()[1:]] for row in rows[1:]])
    for i,name in enumerate(names[1:]):
        kind=motion_types.get(name)
        # OpenSim SimbodyEngine::scaleRotationalDofColumns converts only
        # Coordinate::Rotational (1). Coupled (3) values retain native units,
        # even when their independent driver is a rotational coordinate.
        if kind not in (1,2,3):raise ValueError('Unknown/ambiguous coordinate units: '+name)
        if kind==1 and meta['indegrees'].lower()=='yes':
            q[:,i]=np.radians(q[:,i]);quantum[:,i]=np.radians(quantum[:,i])
    return {'times':data[:,0],'names':names[1:],'coordinates':q,'serialization_quantum':quantum,
            'units':'Only Rotational coordinates converted; Translational and Coupled coordinates retain source native units',
            'source_in_degrees':meta['indegrees'].lower()=='yes'}


def linear_coupling_evidence(table, bindings):
    """Check publisher affine couplers before any dependent-state expansion."""
    rows=[]
    for dependent,independent,slope,intercept in bindings:
        di=table['names'].index(dependent);ii=table['names'].index(independent)
        driver=table['coordinates'][:,ii];observed=table['coordinates'][:,di]
        expected=slope*driver+intercept
        error=np.abs(observed-expected)
        bound=(table['serialization_quantum'][:,di]+abs(slope)*table['serialization_quantum'][:,ii]
               +4*np.finfo(float).eps*(np.abs(observed)+np.abs(expected)+abs(intercept)))
        rows.append({'dependent':dependent,'independent':independent,'slope':slope,'intercept':intercept,
                     'passed':bool(np.all(error<=bound)),'max_error_native_units':float(error.max()),
                     'max_error_to_printed_precision_bound':float(np.max(error/bound)),
                     'bound_basis':'one source printed decimal unit per input, propagated through source affine coupler; floating arithmetic allowance'})
    return rows
