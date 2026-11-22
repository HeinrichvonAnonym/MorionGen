"""Independent optical reconstruction, fixed mechanics and missing-data tests."""
from pathlib import Path
import sys

import ezc3d
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.reference_ik import calibrate,fit,read_optical
from motiogen.evalkit.x.storage import read_text


def write_points(path,names,points,missing=False,analog=0.):
    c=ezc3d.c3d();c['parameters']['POINT']['RATE']['value']=[100.];c['parameters']['POINT']['UNITS']['value']=['mm']
    c['parameters']['POINT']['LABELS']['value']=['QTMMod_'+name for name in names]
    rotation=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
    p=np.ones((4,len(names),len(points)));p[:3]=(points@rotation*1000).transpose(2,1,0)
    c['data']['points']=p
    residuals=np.zeros((1,len(names),len(points)))
    if missing:
        for frame in ([12] if missing is True else missing):residuals[0,names.index('head_top'),frame]=-1
    c['data']['meta_points']['residuals']=residuals
    c['parameters']['ANALOG']['RATE']['value']=[100.]
    c['parameters']['ANALOG']['LABELS']['value']=['force_not_an_input'];c['parameters']['ANALOG']['UNITS']['value']=['N']
    c['data']['analogs']=np.full((1,1,len(points)),analog);c.write(str(path))


def known_model(path):
    import opensim as o
    model=o.Model();pelvis=o.Body('pelvis',10.,o.Vec3(0),o.Inertia(1))
    root=o.FreeJoint('ground_pelvis',model.getGround(),o.Vec3(0),o.Vec3(0),pelvis,o.Vec3(0),o.Vec3(0))
    model.addBody(pelvis);model.addJoint(root)
    for i,name in enumerate(['pelvis_tilt','pelvis_list','pelvis_rotation','pelvis_tx','pelvis_ty','pelvis_tz']):root.upd_coordinates(i).setName(name)
    torso=o.Body('torso',7.,o.Vec3(.2,.2,0),o.Inertia(.5,.6,.7))
    hinge=o.PinJoint('back',pelvis,o.Vec3(0,1.,0),o.Vec3(0),torso,o.Vec3(0),o.Vec3(0));hinge.upd_coordinates(0).setName('back_angle')
    model.addBody(torso);model.addJoint(hinge)
    for name,body,point in [('pelvis_l_asis',pelvis,[.15,.1,.1]),('pelvis_r_asis',pelvis,[.15,.1,-.1]),
        ('pelvis_sac',pelvis,[-.1,0,0]),('trunk_manu',torso,[.1,.3,0]),('trunk_xyph',torso,[.1,.1,0]),('trunk_c7',torso,[-.1,.3,.05])]:
        model.addMarker(o.Marker(name,body,o.Vec3(*point)))
    model.finalizeConnections();state=model.initSystem();model.printToXML(str(path))
    heads={'head_top':[0.,.7,0.],'head_l_ant':[.1,.6,.1],'head_r_ant':[.1,.6,-.1],
           'head_l_post':[-.1,.6,.1],'head_r_post':[-.1,.6,-.1]}
    names=[model.getMarkerSet().get(i).getName() for i in range(model.getMarkerSet().getSize())]+list(heads)
    def observations(angle,tx):
        root.upd_coordinates(3).setValue(state,tx,False);hinge.upd_coordinates(0).setValue(state,angle,False);model.realizePosition(state)
        values=[]
        for name in names:
            v=model.getMarkerSet().get(name).getLocationInGround(state) if name not in heads else torso.findStationLocationInGround(state,o.Vec3(*heads[name]))
            values.append([v[i] for i in range(3)])
        return values
    return names,observations


@pytest.mark.parametrize('missing_frames',[[12],[0,12]])
def test_static_and_ik_preserve_inertia_and_recover_known_optical_motion(tmp_path,monkeypatch,missing_frames):
    import opensim as o
    monkeypatch.chdir(tmp_path);o.Logger.removeFileSink()
    names,observations=known_model(tmp_path/'provided.osim')
    static=np.array([observations(.2,0.) for _ in range(101)]);write_points(tmp_path/'static.c3d',names,static)
    receipt=calibrate(tmp_path/'provided.osim',tmp_path/'static.c3d',tmp_path/'calibration')
    assert receipt['mechanics_unchanged'] and receipt['no_inertial_or_scale_fit']
    assert len(receipt['marker_bodies'])==len(names) and receipt['marker_bodies']['head_top']=='torso'
    t=np.arange(41)/100;angle=.2+.05*np.sin(3*t);tx=.02*t
    source=tmp_path/'s002_20220520_analytical.c3d'
    moving=np.array([observations(a,x) for a,x in zip(angle,tx)]);write_points(source,names,moving,missing=missing_frames,analog=1e7)
    result=fit(tmp_path/'calibration',source,tmp_path/'reference')
    assert result['head_in_torso'] and result['missing_marker_samples']==len(missing_frames) and not result['formal_qualification']
    _,labels,q,_=read_text((tmp_path/'reference/kinematics_raw.mot').read_text())
    np.testing.assert_allclose(q[:,labels.index('back_angle')],angle,atol=2e-5)
    np.testing.assert_allclose(q[:,labels.index('pelvis_tx')],tx,atol=2e-6)
    assert result['body_marker_rms_m']<2e-6 and result['head_in_torso_marker_rms_m']<2e-6
    with np.load(tmp_path/'reference/optical_reference_audit.npz') as data:
        index=data['names'].tolist().index('head_top')
        assert not data['marker_valid'][12,index] and np.isnan(data['observed'][12,index]).all()
    from motiogen.evalkit.x.reference_processing import process
    processed=process(tmp_path/'reference',tmp_path/'processed')
    assert processed['qualification']!='qualified' and processed['no_force_or_inertial_fit']
    assert processed['subject_mass_kg']==66.68 and processed['model_mass_kg']==17.
    assert processed['model_mass_is_not_bw_normalizer']
    with np.load(tmp_path/'processed/reference_kinematics.npz') as data:
        np.testing.assert_array_equal(data['times'],read_optical(source)['times'])
        np.testing.assert_array_equal(data['masses'],[10.,7.])


def test_force_channels_cannot_change_optical_inputs_and_auxiliaries_are_not_duplicated(tmp_path,monkeypatch):
    import opensim as o
    monkeypatch.chdir(tmp_path);o.Logger.removeFileSink();names,observations=known_model(tmp_path/'model.osim')
    positions=np.array([observations(.2,0.) for _ in range(21)])
    extra=[]
    for name,a,b in [('head_l','head_l_ant','head_l_post'),('head_r','head_r_ant','head_r_post'),('head_front','head_l_ant','head_r_ant')]:
        extra.append((positions[:,names.index(a)]+positions[:,names.index(b)])/2)
    positions=np.concatenate((positions,np.stack(extra,axis=1)),axis=1);full=names+['head_l','head_r','head_front']
    write_points(tmp_path/'a.c3d',full,positions,analog=0.);write_points(tmp_path/'b.c3d',full,positions,analog=-3e8)
    a=read_optical(tmp_path/'a.c3d');b=read_optical(tmp_path/'b.c3d')
    assert len(a['auxiliary'])==3 and a['names']==names
    np.testing.assert_array_equal(a['positions'],b['positions']);np.testing.assert_array_equal(a['times'],b['times'])


def test_optical_root_IK_exports_original_free_model_and_recovers_known_motion(tmp_path,monkeypatch):
    import opensim as o
    from motiogen.evalkit.x.reference_optical_root import fit as optical_fit,ROOT_NAMES
    from motiogen.evalkit.x.common import sha256
    monkeypatch.chdir(tmp_path);o.Logger.removeFileSink();names,observations=known_model(tmp_path/'provided.osim')
    write_points(tmp_path/'static.c3d',names,np.array([observations(.2,0.) for _ in range(101)]))
    calibrate(tmp_path/'provided.osim',tmp_path/'static.c3d',tmp_path/'calibration')
    model_path=tmp_path/'calibration/calibrated_model.osim';before=sha256(model_path)
    t=np.arange(41)/100;angle=.2+.05*np.sin(3*t);tx=.02*t;source=tmp_path/'s002_20220520_analytical.c3d'
    write_points(source,names,np.array([observations(a,x) for a,x in zip(angle,tx)]),missing=[0,12],analog=7e8)
    result=optical_fit(tmp_path/'calibration',source,tmp_path/'reference')
    _,labels,q,_=read_text((tmp_path/'reference/kinematics_raw.mot').read_text())
    np.testing.assert_allclose(q[:,labels.index('pelvis_tx')],tx,atol=2e-6)
    np.testing.assert_allclose(q[:,labels.index('back_angle')],angle,atol=2e-5)
    assert result['root_cluster_rms_m']<2e-6 and result['temporary_root_locks_not_exported']
    assert before==sha256(model_path)
    original=o.Model(str(model_path));state=original.initSystem()
    assert all(not original.getCoordinateSet().get(n).getLocked(state) for n in ROOT_NAMES)
    damaged=ezc3d.c3d(str(source));damaged['data']['meta_points']['residuals'][0,names.index('pelvis_sac'),5]=-1
    damaged.write(str(tmp_path/'bad.c3d'))
    with pytest.raises(ValueError,match='Unobservable optical pelvis'):
        optical_fit(tmp_path/'calibration',tmp_path/'bad.c3d',tmp_path/'failed_reference')


def test_root_chart_wrap_and_gimbal_chart_change_preserve_physical_rotation():
    from scipy.spatial.transform import Rotation
    from motiogen.evalkit.x.reference_optical_root import equivalent_euler_near
    for trajectory in [np.array([[.2,.1,3.1],[.21,.11,3.15],[.22,.12,3.2]]),np.array([[.1,1.54,.2],[.11,1.56,.21],[.12,1.58,.22],[.13,1.60,.23]])]:
        previous=None;represented=[]
        for actual in trajectory:
            r=Rotation.from_euler('ZXY',actual);principal=r.as_euler('ZXY');chosen=equivalent_euler_near(principal,previous)
            np.testing.assert_allclose(Rotation.from_euler('ZXY',chosen).as_matrix(),r.as_matrix(),atol=1e-12)
            represented.append(chosen);previous=chosen
        assert np.max(np.abs(np.diff(represented,axis=0)))<.06


def test_quiet_static_interval_is_approved_bound_and_preserves_source_clock(tmp_path,monkeypatch):
    import opensim as o
    import json
    import pytest
    from motiogen.evalkit.x.common import save_json,sha256
    monkeypatch.chdir(tmp_path);o.Logger.removeFileSink();names,observations=known_model(tmp_path/'model.osim')
    positions=np.array([observations(.7 if i<10 else .2,0.) for i in range(150)])
    source=tmp_path/'idling.c3d';write_points(source,names,positions,analog=9e8)
    evidence=tmp_path/'approved.json';save_json(evidence,dict(status='user_approved_optical_quiet_static',source_sha256=sha256(source),
        no_force_or_prediction_based_selection=True,start_frame_index=10,end_frame_index=109))
    result=calibrate(tmp_path/'model.osim',source,tmp_path/'quiet_calibration',evidence)
    assert result['selected_frames']==100 and result['calibration_source_kind']=='optically_verified_quiet_idling'
    assert result['window_evidence_sha256']==sha256(evidence)
    times=read_optical(source)['times']
    with np.load(tmp_path/'quiet_calibration/static_calibration.npz') as values:
        np.testing.assert_array_equal(values['times'],times[10:110])
    bad=json.loads(evidence.read_text());bad['source_sha256']='wrong';save_json(tmp_path/'bad.json',bad)
    with pytest.raises(ValueError,match='approved optical source evidence'):
        calibrate(tmp_path/'model.osim',source,tmp_path/'bad_calibration',tmp_path/'bad.json')
def test_reference_batch_retains_input_and_native_worker_failures(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from motiogen.evalkit.x import reference_batch
    from motiogen.evalkit.x.common import sha256
    monkeypatch.setattr(reference_batch,'ROOT',tmp_path)
    monkeypatch.setattr(reference_batch,'data_root',lambda value:tmp_path)
    monkeypatch.setattr(reference_batch.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=-11))
    source=tmp_path/'source.c3d';source.write_bytes(b'identity')
    calibration=tmp_path/'calibration';calibration.mkdir();receipt=calibration/'calibration.json';receipt.write_text('{}')
    common=dict(source=str(source),calibration=str(calibration),calibration_receipt_sha256=sha256(receipt))
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(selection_uses_X_error=False,cases=[
        dict(common,source_original_id='first',source_sha256='wrong'),dict(common,source_original_id='second',source_sha256=sha256(source))])))
    output=tmp_path/'outputs/batch'
    result=reference_batch.run(manifest,output,workers=2,external_root=tmp_path)
    assert result=={'completed':2,'failures':2}
    saved=json.loads((output/'index.json').read_text())
    assert saved['registered_originals']==2 and saved['uncompleted_original_ids']==[]
    assert saved['results'][1]['exit_code']==-11 and saved['results'][1]['failure_stage']=='fit-reference'
    assert 'changed' in saved['results'][0]['error']
