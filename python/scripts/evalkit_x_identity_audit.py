#!/usr/bin/env python3
"""Audit every Han _full/base source family without treating exports as records."""
import argparse
from pathlib import Path
import sys
import numpy as np
import ezc3d

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root,save_json,sha256,stamp


def run(source,output):
    if output.exists():raise FileExistsError('Preserve earlier identity-audit failures')
    output.mkdir(parents=True);files=list(source.rglob('*.c3d'));rows=[]
    for full in sorted(source.rglob('*_full.c3d')):
        base=full.with_name(full.name.replace('_full.c3d','.c3d'))
        if not base.exists():raise ValueError('Unpaired full export requires explicit source identity audit')
        a,b=ezc3d.c3d(str(base)),ezc3d.c3d(str(full));na=a['parameters']['POINT']['LABELS']['value'];nb=b['parameters']['POINT']['LABELS']['value'];common=[n for n in na if n in nb]
        fa=int(a['header']['points']['first_frame']);fb=int(b['header']['points']['first_frame']);pa=a['data']['points'];pb=b['data']['points'];start=max(fa,fb);end=min(fa+pa.shape[-1],fb+pb.shape[-1])
        subject,trial=base.stem.split('_',1)
        row=dict(original_family_id=subject+':'+trial,base=str(base),full=str(full),base_sha256=sha256(base),full_sha256=sha256(full),base_first_frame=fa,full_first_frame=fb,base_frames=pa.shape[-1],full_frames=pb.shape[-1],overlapping_acquisition_frames=max(0,end-start),source_name_family_same_original_candidate=True)
        if a['parameters']['POINT']['RATE']['value']!=b['parameters']['POINT']['RATE']['value'] or a['parameters']['POINT']['UNITS']['value']!=b['parameters']['POINT']['UNITS']['value']:raise ValueError('Source family clock/unit mismatch needs separate audit')
        if end>start:
            ia=[na.index(n)for n in common];ib=[nb.index(n)for n in common];sa=slice(start-fa,end-fa);sb=slice(start-fb,end-fb);x=pa[:3,ia,sa];y=pb[:3,ib,sb]
            valid=(pa[3,ia,sa]>=0)&(pb[3,ib,sb]>=0)&np.isfinite(x).all(axis=0)&np.isfinite(y).all(axis=0)
            diff=np.linalg.norm(x-y,axis=0);row.update(common_markers=len(common),point_units=a['parameters']['POINT']['UNITS']['value'],finite_valid_point_pairs=int(valid.sum()),max_common_valid_point_difference_source_units=float(diff[valid].max())if valid.any()else None,matching_finite_valid_point_values=bool(np.all(x[:,valid]==y[:,valid]))if valid.any()else None,overlap_base_fraction=(end-start)/pa.shape[-1])
        rows.append(row)
        save_json(output/'audit.json',dict(time=stamp(),status='source_export_identity_audit',raw_files=len(files),full_base_pairs=len(rows),conservative_capture_families=len(files)-len(rows),
            rows=rows,source_only=True,no_force_or_prediction_read=True,identity_rule='Same subject/date/action/repetition _full/base are retained as source variants of one candidate capture family; optical identity audited separately, no new independent unit from a format/crop variant',
            formal_eligibility=False,implementation_sha256=sha256(__file__)))
    print(dict(raw_files=len(files),full_base_pairs=len(rows),conservative_capture_families=len(files)-len(rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args();root=data_root(a.data_root);out=Path(a.output).resolve()
    if not out.is_relative_to(root):raise ValueError('Keep source audit artifacts on external volume')
    run(Path(a.source),out)
