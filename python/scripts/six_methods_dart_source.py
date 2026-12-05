"""Measure the DART prediction channel against its upstream SMPL-X pose channel."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import smplx
import torch


def checked(record):
    path=Path(record["path"])
    hasher=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            hasher.update(chunk)
    if hasher.hexdigest()!=record["sha256"]:
        raise ValueError("DART source-layer SHA mismatch")
    return path


def main():
    plan=json.loads(Path(sys.argv[1]).read_text())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with np.load(checked(plan["prediction"]),allow_pickle=False) as pred, np.load(checked(plan["pose"]),allow_pickle=False) as z:
        if str(z["gender"])!="male" or np.any(z["betas"]!=0):
            raise ValueError("generated DART identity differs from registered male zero shape")
        model=smplx.build_layer(str(checked(plan["smplx"])),model_type="smplx",gender="male",ext="npz",
                                dtype=torch.float64,num_pca_comps=12).eval()
        rotations=z["global_orient"]
        body=z["body_pose"]
        transl=z["transl"]
        betas=z["betas"]
        n=len(transl)
        if betas.ndim==1:
            betas=np.broadcast_to(betas,(n,len(betas)))
        betas=np.broadcast_to(betas,(n,betas.shape[-1]))
        fk=[]
        with torch.no_grad():
            for start in range(0,n,16):
                part=slice(start,start+16)
                tensor=lambda a: torch.from_numpy(np.array(a[part],dtype=np.float64,copy=True))
                result=model(global_orient=tensor(rotations[:,None]),body_pose=tensor(body),transl=tensor(transl),betas=tensor(betas))
                fk.append(result.joints[:,:22].cpu().numpy())
        predicted=pred["joints"]
        points=np.concatenate(fk)
        if points.shape!=predicted.shape:
            raise ValueError("DART predicted and FK clocks differ")
        np.savez_compressed(plan["output"],prediction_m=predicted,native_fk_m=points,
                            time=pred["times"] if "times" in pred else np.arange(n)/float(pred["fps"]),
                            names=pred["joint_names"])


if __name__=="__main__":
    main()
