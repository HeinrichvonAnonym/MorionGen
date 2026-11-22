#!/usr/bin/env python3
"""Analytical solver timing only: this is not an empirical force validation."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.solver import Contact,solve
from motiogen.evalkit.x.common import save_json,sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--frames',type=int,nargs='+',default=[100,400]);parser.add_argument('--output',required=True)
    args=parser.parse_args();rows=[]
    for count in args.frames:
        t=np.linspace(0,2,count);com=np.zeros((count,3));com[:,1]=1;com[:,0]=.03*np.sin(np.pi*t)
        target=np.zeros_like(com);target[:,1]=500;target[:,0]=-50*.03*np.pi**2*np.sin(np.pi*t)
        contacts=[]
        for sign in [-1,1]:
            vertices=np.tile([[-.2,0,-.06],[-.2,0,.06],[.2,0,.06],[.2,0,-.06]],(count,1,1));vertices[:,:,2]+=.14*sign
            desc=dict(id=str(sign),body='foot',support='floor',kind='foot',contact_type='unilateral_region',assignment_evidence='analytical timing fixture')
            contacts.append(Contact(desc,np.ones(count,bool),np.tile([0,0,.14*sign],(count,1)),np.tile([[1.,0,0],[0,0,1],[0,-1,0]],(count,1,1)),vertices))
        started=time.monotonic();p,rf,rm=solve(t,target,np.zeros_like(com),com,contacts,500,1.7)
        row=dict(frames=count,wall_s=time.monotonic()-started,solver_reported_s=p.metadata['elapsed_s'],
            force_residual_max_N=float(np.max(np.linalg.norm(rf,axis=1))),fixture='analytical numerical timing only; no empirical GT or parameter selection')
        rows.append(row);print(row,flush=True)
        save_json(args.output,dict(solver_sha256=sha256(ROOT/'utils/motiogen/evalkit/x/solver.py'),cases=rows))


if __name__=='__main__':main()
