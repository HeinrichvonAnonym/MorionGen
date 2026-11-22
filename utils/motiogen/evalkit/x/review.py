"""Traceable scientific plots and a local interactive R/load review entry."""
import html
import json
import math
from pathlib import Path

import numpy as np

from .common import save_json, sha256
from .wrench import WrenchSeries


def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def case(source,baseline,destination,prediction=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import opensim as osim
    source=Path(source);baseline=Path(baseline);destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    receipt=json.loads((source/'source.receipt.json').read_text());summary=json.loads((baseline/'baseline.json').read_text())
    gold=WrenchSeries.load(source/'upstream_body_loads.npz')
    predicted=WrenchSeries.load(prediction) if prediction else None
    if predicted is not None and not np.array_equal(predicted.times,gold.times):
        raise ValueError('Display needs declared same-clock loads; never visually align by error')
    with np.load(baseline/'reference_kinematics.npz',allow_pickle=False) as arrays:k={name:arrays[name] for name in arrays.files}
    with np.load(baseline/'closure.npz',allow_pickle=False) as arrays:closure={name:arrays[name] for name in arrays.files}
    bw=float(k['masses'].sum()*np.linalg.norm(k['gravity']));times=k['times']
    complete=np.array([s.endswith('.notMissingGRF') for s in receipt['source_missing_grf_reasons']])
    fig,axes=plt.subplots(3,1,figsize=(11,7.2),sharex=True,layout='constrained')
    axes[0].plot(times,closure['required_force'][:,1]/bw,label='Required by fixed R/model',color='#4663d6',lw=1.)
    axes[0].plot(times,gold.force[:,:,1].sum(1)/bw,label='Upstream allocation of sensor measurements',color='#168064',lw=1.5)
    axes[0].set_ylabel('Total vertical force / BW');axes[0].legend(loc='upper right',fontsize=8)
    for c,desc in enumerate(gold.contacts):axes[1].plot(times,gold.force[:,c,1]/bw,label=desc['id'])
    axes[1].set_ylabel('Per-foot vertical force / BW');axes[1].legend(loc='upper right',fontsize=8)
    axes[2].plot(times,np.linalg.norm(closure['residual_force'],axis=1)/bw,label='Force closure norm / BW',color='#b44939')
    axes[2].set_ylabel('Closure norm / model BW')
    axes[2].set_xlabel('C3D acquisition-frame clock (s)' if receipt['times_scope'].startswith('source acquisition') else
                       'B3D supplied local segment time (s); source clock unresolved')
    for ax in axes:
        ax.fill_between(times,0,1,where=~complete,color='#85909e',alpha=.14,transform=ax.get_xaxis_transform(),label='Source GRF flagged incomplete')
        ax.grid(alpha=.18)
    fig.suptitle('R + source measured X: diagnostic only; no X prediction or acceptance claim',fontsize=11)
    fig.savefig(destination/'synchronization.png',dpi=150);fig.savefig(destination/'synchronization.svg');plt.close(fig)
    model=osim.Model(str(source/'source_kinematic_model.osim'));model.initSystem();names=list(k['body_names']);edges=[]
    for i in range(model.getJointSet().getSize()):
        joint=model.getJointSet().get(i);parent=joint.getParentFrame().findBaseFrame().getName();child=joint.getChildFrame().findBaseFrame().getName()
        if parent in names and child in names:edges.append([names.index(parent),names.index(child)])
    with np.load(source/'source_markers.npz',allow_pickle=False) as markers:
        head=markers['positions'][:,list(markers['names']).index('head_top')] if 'head_top' in markers['names'] else None
    data=dict(times=times,origins=k['origins'],body_names=names,edges=edges,head=head,force=gold.force,
              point=gold.reference,cop=gold.cop,cop_valid=gold.cop_valid,com=closure['com'],required=closure['required_force'],
              complete=complete,missing=receipt['source_missing_grf_reasons'],bw=bw,
              predicted_force=predicted.force if predicted else None,predicted_point=predicted.reference if predicted else None)
    encoded=json.dumps(clean(data),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
    template=(Path(__file__).with_name('viewer.html')).read_text()
    page=template.replace('__DATA__',encoded).replace('__TITLE__',html.escape(receipt['name'])).replace('__SOURCE__',html.escape(str(source)))
    page=page.replace('__BLOCKERS__',''.join('<li>'+html.escape(s)+'</li>' for s in receipt['blockers']))
    (destination/'index.html').write_text(page)
    save_json(destination/'review_receipt.json',dict(status='diagnostic_review_only_not_formal_acceptance',source=str(source),baseline=str(baseline),
        source_receipt_sha256=sha256(source/'source.receipt.json'),baseline_receipt_sha256=sha256(baseline/'baseline.json'),
        numerical_metrics_unchanged=True,visual_signoff='pending',prediction_present=predicted is not None,
        frames=len(times),all_failure_links_preserved=True,summary={k:v for k,v in summary.items() if k not in ['identity','id_columns']}))
    return destination/'index.html'
