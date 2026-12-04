"""Native OpenSim IK, SO and JointReaction entry points for X5.

SO uses the existing muscle.py / biomech.static_optimization convention only;
no legacy fitting, force estimator or geometry calibration is invoked.
"""
from pathlib import Path
import numpy as np
from .s9_load_access import verify


def storage(path,time,names,values,degrees=False):
    values=np.asarray(values)
    if values.shape!=(len(time),len(names)) or not np.isfinite(values).all():raise ValueError('storage_finite_shape')
    with Path(path).open('x') as f:
        f.write('X5\nversion=1\nnRows='+str(len(time))+'\nnColumns='+str(len(names)+1)+'\ninDegrees='+('yes' if degrees else 'no')+'\nendheader\ntime\t'+'\t'.join(names)+'\n')
        np.savetxt(f,np.c_[time,values],fmt='%.16g',delimiter='\t')


def read_storage(path):
    text=Path(path).read_text().splitlines();end=next(i for i,l in enumerate(text) if l.strip().lower()=='endheader');names=text[end+1].split()
    v=np.loadtxt(text[end+2:],ndmin=2)
    if v.shape[1]!=len(names):raise ValueError('storage_width')
    return v[:,0],names[1:],v[:,1:]


def trc(path,time,names,points):
    hz=1/np.median(np.diff(time));n=len(time);m=len(names)
    with Path(path).open('x') as f:
        f.write('PathFileType\t4\t(X/Y/Z)\t'+str(path)+'\nDataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n')
        f.write(f'{hz:.12g}\t{hz:.12g}\t{n}\t{m}\tm\t{hz:.12g}\t1\t{n}\nFrame#\tTime\t'+'\t\t\t'.join(names)+'\t\t\n')
        f.write('\t\t'+'\t'.join(a+str(i+1) for i in range(m) for a in 'XYZ')+'\n\n')
        np.savetxt(f,np.c_[np.arange(1,n+1),time,points.reshape(n,-1)],delimiter='\t',fmt='%.16g')


def reference_ik(model_ref,raw,output):
    import opensim as osim
    osim.Logger.removeFileSink();verify(model_ref);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    names=['GC_'+n for n in raw.names];trc(output/'markers.trc',raw.times,names,raw.original_only())
    model=osim.Model(model_ref['path']);model.initSystem();tasks=osim.IKTaskSet()
    for name in names:
        task=osim.IKMarkerTask();task.setName(name);task.setWeight(1.);task.setApply(True);tasks.cloneAndAppend(task)
    tool=osim.InverseKinematicsTool();tool.setName('reference');tool.setModel(model);tool.setMarkerDataFileName(str(output/'markers.trc'));tool.setStartTime(float(raw.times[0]));tool.setEndTime(float(raw.times[-1]));tool.setOutputMotionFileName(str(output/'coordinates.mot'));tool.set_report_errors(True);tool.set_report_marker_locations(False);tool.set_IKTaskSet(tasks);tool.setResultsDir(str(output));tool.printToXML(str(output/'ik_setup.xml'));tool.run()
    t,n,q=read_storage(output/'coordinates.mot');coords=model.getCoordinateSet();order=[coords.get(i).getName() for i in range(coords.getSize())];q=q[:,[n.index(k) for k in order]]
    for i in range(coords.getSize()):
        if int(coords.get(i).getMotionType())==1:q[:,i]*=np.pi/180
    return t,order,q


def external_loads(output,time,w):
    import opensim as osim
    output=Path(output);names=[];arrays=[];loads=osim.ExternalLoads();loads.setDataFileName(str(output/'forces.sto'))
    for i,side in enumerate(('l','r')):
        names += [f'{side}_{kind}{a}' for kind in ('F','p','M') for a in 'xyz'];arrays += [w[:,i,:3],np.zeros((len(time),3)),w[:,i,3:]]
        force=osim.ExternalForce();force.setName(side);force.set_applied_to_body('calcn_'+side);force.set_force_expressed_in_body('ground');force.set_point_expressed_in_body('ground');force.set_force_identifier(side+'_F');force.set_point_identifier(side+'_p');force.set_torque_identifier(side+'_M');loads.cloneAndAppend(force)
    storage(output/'forces.sto',time,names,np.concatenate(arrays,axis=1));loads.printToXML(str(output/'grf.xml'))


def so_jrf(model_ref,time,names,q,w,output):
    import opensim as osim
    import biomech
    osim.Logger.removeFileSink();output=Path(output);output.mkdir(parents=True,exist_ok=False);verify(model_ref)
    (output/'model.osim').write_bytes(Path(model_ref['path']).read_bytes())
    storage(output/'coordinates.mot',time,names,q,degrees=False);external_loads(output,time,w)
    osim.Logger.setLevelString('info');osim.Logger.addFileSink(str(output/'native.log'))
    summary=biomech.static_optimization(output,float(time[0]),float(time[-1]),step=2,unlock=())
    analysis=osim.JointReaction();analysis.setName('jrf');analysis.setStartTime(float(time[0]));analysis.setEndTime(float(time[-1]));analysis.setStepInterval(2)
    def array(values):
        a=osim.ArrayStr()
        for v in values:a.append(v)
        return a
    analysis.setJointNames(array(['walker_knee_l','walker_knee_r','back']));analysis.setOnBody(array(['child']));analysis.setInFrame(array(['child']));analysis.setForcesFileName(str(output/'so/so_so_force.sto'))
    tool=osim.AnalyzeTool();tool.setName('reaction');tool.setModelFilename(str(output/'model_so.osim'));tool.setCoordinatesFileName(str(output/'coordinates.mot'));tool.setExternalLoadsFileName(str(output/'grf.xml'));tool.setLowpassCutoffFrequency(-1);tool.setInitialTime(float(time[0]));tool.setFinalTime(float(time[-1]));tool.setResultsDir(str(output/'jrf'));tool.setReplaceForceSet(False);tool.getAnalysisSet().cloneAndAppend(analysis);tool.printToXML(str(output/'jrf_setup.xml'))
    if not osim.AnalyzeTool(str(output/'jrf_setup.xml')).run():raise RuntimeError('native_JointReaction_failed')
    osim.Logger.removeFileSink();osim.Logger.setLevelString('error')
    log=(output/'native.log').read_text();import re
    from .core.s9_load_metrics import so_failed_times
    summary['SO_failure_messages']=len(so_failed_times(log))
    tt,_,_=read_storage(output/'so/so_so_activation.sto');summary['SO_output_samples']=len(tt)
    summary['SO_failure_fraction']=min(1.,summary['SO_failure_messages']/max(1,len(tt)))
    return summary
