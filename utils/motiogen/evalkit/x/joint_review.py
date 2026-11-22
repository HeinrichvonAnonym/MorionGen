"""Scientific plots of model-tree moment diagnostics; not force acceptance."""
import json
from pathlib import Path

import numpy as np


def case(directory,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory,destination=map(Path,(directory,destination));destination.mkdir(parents=True,exist_ok=True)
    result=json.loads((directory/'joint_baseline.json').read_text())
    with np.load(directory/'net_joint_moments.npz') as data:
        times=data['times'];names=data['joint_names'].tolist();norm=np.linalg.norm(data['moments_Nm'],axis=2)
    fig,axes=plt.subplots(3,1,figsize=(11,8),layout='constrained')
    for name in ['hip_r','hip_l','walker_knee_r','walker_knee_l','ankle_r','ankle_l']:
        if name in names:axes[0].plot(times,norm[:,names.index(name)],label=name,lw=1)
    for name in ['back','acromial_r','acromial_l','elbow_r','elbow_l']:
        if name in names:axes[1].plot(times,norm[:,names.index(name)],label=name,lw=1)
    for ax in axes[:2]:
        ax.set_ylabel('3D net moment norm (Nm)');ax.grid(alpha=.2);ax.legend(fontsize=8,ncols=3)
        ax.set_xlabel('Physical C3D acquisition clock (s)')
    rows=result['pin_axis_id_comparison'];axes[2].bar([r['joint'] for r in rows],[r['interior_rmse_Nm'] for r in rows],color='#4c7297')
    axes[2].set_ylabel('Pin-axis vs ID RMSE (Nm)');axes[2].tick_params(axis='x',rotation=30,labelsize=8);axes[2].grid(axis='y',alpha=.2)
    axes[2].set_title('Independent scalar check; custom/coupled joints are not equated to Cartesian moments',fontsize=9)
    fig.suptitle(directory.name+': fixed R + upstream force allocation; diagnostic, not per-contact GT',fontsize=11)
    fig.savefig(destination/'joint_moments.png',dpi=150);fig.savefig(destination/'joint_moments.svg');plt.close(fig)
    return destination/'joint_moments.png'
