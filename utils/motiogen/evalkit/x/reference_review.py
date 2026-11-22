"""Traceable optical/model/native-sensor reference review; no X prediction."""
import html
import json
from pathlib import Path

import numpy as np

from .common import save_json,sha256
from .review import clean
from .storage import read_text
from .wrench import WrenchSeries


def case(processed,native_baseline,output,previous_reference=None,previous_description='同钟旧参考运动'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import opensim as osim
    osim.Logger.removeFileSink()
    processed,native_baseline,output=map(Path,(processed,native_baseline,output));output.mkdir(parents=True,exist_ok=True)
    meta=json.loads((processed/'reference_kinematics.json').read_text());ik=Path(meta['reference_ik']);bw=meta['bw_N']
    with np.load(processed/'reference_kinematics.npz') as d:k={key:d[key] for key in d.files}
    with np.load(ik/'optical_reference_audit.npz') as d:observed=d['observed'];errors=d['marker_error_m'];names=d['names'].tolist()
    with np.load(native_baseline/'closure.npz') as d:closure={key:d[key] for key in d.files}
    native=WrenchSeries.load(native_baseline/'native/native_sensors.npz');times=k['times'];indices=np.rint((times-native.times[0])*native.metadata['native_analog_rate_hz']).astype(int)
    old=None
    if previous_reference:
        with np.load(previous_reference) as d:
            old=dict(times=d['times'],origins=d['origins'],body_names=d['body_names'].tolist())
    head=np.array([n.startswith('head_') for n in names]);fig,ax=plt.subplots(3,1,figsize=(11,7.5),sharex=True,layout='constrained')
    for label,mask,color in [('Body optical markers',~head,'#4663d6'),('Head markers attached to torso',head,'#cb7e27')]:
        ax[0].plot(times,np.sqrt(np.nanmean(errors[:,mask]**2,axis=1))*1000,label=label,color=color,lw=1)
    ax[0].set_ylabel('Raw IK marker RMS (mm)');ax[0].legend(fontsize=8)
    ax[1].plot(times,closure['required_force'][:,1]/bw,label='Required by rebuilt fixed R',color='#4663d6')
    ax[1].plot(times,closure['measured_force'][:,1]/bw,label='Sum of native plate channels',color='#168064',lw=1)
    ax[1].set_ylabel('Vertical force / recorded BW');ax[1].legend(fontsize=8)
    ax[2].plot(times,np.linalg.norm(closure['residual_force'],axis=1)/bw,color='#b94e43')
    ax[2].set_ylabel('Force closure norm / BW');ax[2].set_xlabel('Physical C3D acquisition-frame clock (s)')
    for axis in ax:axis.grid(alpha=.2)
    fig.suptitle('Reference reconstruction and native measurement audit; no X prediction / acceptance',fontsize=11)
    fig.savefig(output/'synchronization.png',dpi=150);fig.savefig(output/'synchronization.svg');plt.close(fig)
    display=np.unique(np.r_[np.arange(0,len(times),max(1,int(np.ceil(len(times)/900)))),len(times)-1])
    model=osim.Model(meta['model']);state=model.initSystem();coords=model.getCoordinateSet();markers=model.getMarkerSet()
    _,labels,q,_=read_text((processed/'kinematics.mot').read_text());predicted=[]
    for i in display:
        for name,value in zip(labels,q[i]):coords.get(name).setValue(state,float(value),False)
        model.realizePosition(state)
        predicted.append([[markers.get(n).getLocationInGround(state)[j] for j in range(3)] for n in names])
    previous=[]
    for i in display:
        if old is None or times[i]<old['times'][0]-1e-8 or times[i]>old['times'][-1]+1e-8:previous.append(None)
        else:
            j=int(np.argmin(np.abs(old['times']-times[i])))
            if abs(old['times'][j]-times[i])>1e-8:raise ValueError('Display reference clocks differ; no visual offset search')
            previous.append(old['origins'][j,[old['body_names'].index(n) for n in k['body_names']]])
    edges=[[int(parent),i] for i,parent in enumerate(k['body_parents']) if parent>=0]
    native_audit=json.loads((native_baseline/'native/native_sensor_audit.json').read_text());rotation=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
    corners=np.array(native_audit['source_corners']);corners=np.moveaxis(corners,-1,0).transpose(0,2,1)*.001@rotation.T
    data=dict(times=times[display],origins=k['origins'][display],body_names=k['body_names'].tolist(),edges=edges,
        head=None,optical=observed[display],marker_prediction=np.array(predicted),previous=previous,plate_corners=corners,
        force=native.force[indices[display]],point=native.reference[indices[display]],cop=np.full_like(native.force[indices[display]],np.nan),
        cop_valid=np.zeros(native.force_valid[indices[display]].shape,bool),com=closure['com'][display],required=closure['required_force'][display],
        complete=np.zeros(len(display),bool),missing=['contact assignment not certified']*len(display),bw=bw,height_m=meta['height_m'],predicted_force=None,reference_reconstruction=True)
    template=Path(__file__).with_name('viewer.html').read_text();encoded=json.dumps(clean(data),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
    page=template.replace('__DATA__',encoded).replace('__TITLE__',html.escape(meta['source_original_id'])).replace('__SOURCE__',html.escape(str(processed)))
    page=page.replace('R + 上游测力分配链路：','独立参考 + 原生测力：')
    page=page.replace('固定配套参考运动和惯性模型，检查运动回读、外力导出、物理时间与 ID。当前外力是上游根据传感器数据分配的每脚输出，不能直接当作独立每脚 GT；原始力板分配尚待认证。此页不能证明外力估计准确或阶段通过。','保持配套机械模型，通过静态全光学标记标定及 IK 重建运动。橙点为原始光学标记，蓝点为模型标记，灰色骨段为'+html.escape(previous_description)+'。绿色箭头为原生力板合力，没有拆成每脚 GT。头部仍并入躯干，未运行 X 预测或宣告验收。')
    page=page.replace('绿：测得的每脚力','绿：原生力板合力').replace('；橙圈：有效承重 COP','；橙点：光学标记')
    page=page.replace('全身所需力、实测每脚力与闭合偏差同步曲线','光学标记误差、所需合力、原生力板合力与闭合偏差')
    page=page.replace('灰色区间为源文件标记的测力不完整阶段；仍完整保留，不按残余大小删去。','所有原记录帧和原生波形保留；显示帧仅为浏览器抽样，数值报告没有降采样删帧。首图是未滤波 IK 的标记误差，后两图使用已声明的 30 Hz 参考处理。')
    page=page.replace('__BLOCKERS__','<li>接触及原生测力分配尚未认证；同板双脚不得独立拆分 GT。</li><li>头部并入躯干、标记误差及缺测需保留。</li><li>共同评分带宽、完整事件、正式数值与用户视觉验收尚未完成。</li>')
    (output/'index.html').write_text(page)
    save_json(output/'review_receipt.json',dict(status='reference_diagnostic_only',processed_reference=str(processed),native_baseline=str(native_baseline),
        source_reference_sha256=sha256(processed/'reference_kinematics.npz'),original_frames=len(times),display_frames=len(display),
        display_sampling_does_not_change_scoring=True,user_visual_signoff='pending',X_prediction_present=False))
    return output/'index.html'
