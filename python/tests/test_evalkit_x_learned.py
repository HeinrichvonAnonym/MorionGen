"""Physical-frame, source-identity and subject-isolation checks for learned X."""
from pathlib import Path
from dataclasses import replace
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.learned_prior import features, fit, targets, world_loads, record_weights, grid, RidgePrior, BODY_NAMES
from motiogen.evalkit.x.learned_data import associations, intervals, antialias_labels
from motiogen.evalkit.x.learned_cv import predict_fixed
from motiogen.evalkit.x.solver import Contact
from motiogen.evalkit.x.wrench import WrenchSeries, shift_moment


def fixture():
    t = np.linspace(0, .08, 21)
    n = len(t)
    center = np.tile([0., 1., 0.], (n, 1))
    k = dict(times=t, centers=np.tile(center[:, None], (1,22,1)), rotations=np.tile(np.eye(3), (n, 22, 1, 1)),
             masses=np.full(22,60./22), inertias_body=np.tile(np.eye(3),(22,1,1)), gravity=np.array([0., -10., 0.]), body_names=np.array(BODY_NAMES))
    cs = []
    for i, side in enumerate(['l', 'r']):
        ref = np.tile([(-1 if i == 0 else 1)*.15, 0., 0.], (n, 1))
        verts = ref[:, None]+np.array([[-.1, 0., -.05], [.1, 0., -.05], [.1, 0., .05], [-.1, 0., .05]])
        cs.append(Contact(dict(id='foot_'+side, body='foot', kind='foot', contact_type='unilateral_region', support='floor', assignment_evidence='analytical fixture'),
                          np.ones(n, bool), ref, np.tile([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]], (n,1,1)), verts))
    return k, cs


def test_features_are_proper_world_frame_invariant_and_do_not_depend_on_clock_origin():
    k, cs = fixture()
    x = features(k, cs, 600., 1.7)[0]
    r = Rotation.from_rotvec([.4, -.7, .2]).as_matrix()
    shift = np.array([4., -2., 8.])
    moved = dict(k, times=k['times']+37., centers=k['centers']@r.T+shift,
                 rotations=np.einsum('ij,tbjk->tbik', r, k['rotations']), gravity=r@k['gravity'])
    contacts = [Contact(c.description, c.active, c.reference@r.T+shift, r@c.basis, c.vertices@r.T+shift) for c in cs]
    np.testing.assert_allclose(features(moved, contacts, 600., 1.7)[0], x, atol=1e-9)


def test_feature_schema_is_body_order_independent_and_interval_derivatives_use_full_record():
    k, cs = fixture()
    k['centers'] += np.arange(22)[None,:,None]*np.array([.003,.001,-.002])
    k['centers'][:,:,1] += (.004*np.sin(79*k['times']))[:,None]
    x = features(k, cs, 600., 1.7)[0]
    order = np.arange(22)[::-1]
    moved = dict(k, centers=k['centers'][:,order], rotations=k['rotations'][:,order],
                 masses=k['masses'][order], inertias_body=k['inertias_body'][order], body_names=k['body_names'][order])
    np.testing.assert_allclose(features(moved, cs, 600., 1.7)[0], x, atol=1e-9)
    selected = np.arange(5,13)
    np.testing.assert_allclose(features(k, cs, 600., 1.7, selected)[0], x[selected], atol=1e-12)


def test_wrench_target_is_independent_of_source_moment_point_and_roundtrips():
    k, cs = fixture()
    rng = np.random.default_rng(41)
    f, m = rng.normal(size=(2, len(k['times']), 2, 3))
    old = rng.normal(size=f.shape)
    refs = np.stack([c.reference for c in cs], axis=1)
    r = np.tile(Rotation.from_rotvec([.3, .5, -.4]).as_matrix(), (len(f), 1, 1))
    a = targets(f, m, old, refs, r, 600., 1.7)
    other = old+np.array([.03, .2, -.8])
    b = targets(f, shift_moment(f, m, old, other), other, refs, r, 600., 1.7)
    np.testing.assert_allclose(a, b, atol=1e-15)
    pf, pm = world_loads(a, r, 600., 1.7)
    np.testing.assert_allclose(pf, f, atol=1e-14)
    np.testing.assert_allclose(pm, shift_moment(f, m, old, refs), atol=1e-14)


def record(subject, value, original=None):
    rng = np.random.default_rng(value)
    x = rng.normal(size=(30, 5))
    return dict(dataset='han', subject=subject, original_id=original or subject+':capture', features=x,
                targets=rng.normal(size=(30, 12)), weights=np.full(30, 1/30))


def test_fitting_rejects_outer_subject_alias_duplication_and_nonhan():
    a, b = record('s001', 1), record('s002', 2)
    with pytest.raises(ValueError, match='held-out'):
        fit([a, b], .1, ['s002'])
    with pytest.raises(ValueError, match='Duplicate'):
        fit([a, dict(b, original_id=a['original_id'])], .1)
    with pytest.raises(ValueError, match='Duplicate'):
        fit([dict(a, original_id='s005:20220610_balletsmalljump_1'), dict(b, original_id='s005:20220610_balletsmalljump_1_full')], .1)
    with pytest.raises(ValueError, match='Only Han'):
        fit([dict(a, dataset='opencap')], .1)
    model = fit([a], .1, ['s002'])
    np.testing.assert_allclose(model.mean, a['features'].mean(axis=0))
    assert model.metadata['training_subjects'] == ['s001']


def test_original_duration_weight_and_split_invariance():
    times = np.linspace(0, 2, 21)
    a = record_weights([times])[0]
    b, c = record_weights([times[:11], times[10:]])
    joined = np.r_[b[:-1], b[-1]+c[0], c[1:]]
    np.testing.assert_allclose(a, joined, atol=1e-15)
    assert np.isclose(sum(x.sum() for x in record_weights([times, times+4])), 1)


def test_artifact_roundtrip_and_checksum(tmp_path):
    model = fit([record('s001', 1), record('s002', 2)], .1)
    p = tmp_path/'model.npz'
    model.save(p)
    loaded = RidgePrior.load(p)
    x = record('s003', 3)['features']
    np.testing.assert_allclose(model.predict(x), loaded.predict(x))
    p.write_bytes(p.read_bytes()+b'changed')
    with pytest.raises(ValueError, match='changed'):
        RidgePrior.load(p)


def test_source_association_tracks_plate_switch_but_never_splits_shared_plate():
    containment = np.zeros((15, 2, 3), bool)
    containment[:5, 0, 0] = True
    containment[:5, 1, 1] = True
    containment[5:10, :, 0] = True  # both feet same plate, cannot split
    containment[10:, 0, 2] = True
    containment[10:, 1, 1] = True
    active = np.zeros((15, 3), bool)
    pairs = associations(containment, active, dict(foot_l=[1,3], foot_r=[2]))
    assert intervals(pairs) == [dict(first_frame=0, last_frame=4, sensors_0based=[0,1], samples=5, retained_for_diagnostic=True),
                                 dict(first_frame=10, last_frame=14, sensors_0based=[2,1], samples=5, retained_for_diagnostic=True)]
    active[2, 2] = True
    assert np.all(associations(containment, active, dict(foot_l=[1,3], foot_r=[2]))[2] == -1)


def test_label_antialias_preserves_sample_phase_and_moment_change():
    t = np.arange(161)/2000+2.
    f = np.tile([10., 300., 20.], (len(t), 2, 1))
    ref = np.tile([.1, 0., -.2], f.shape[:2]+(1,))
    moment = -np.cross(ref, f)
    desc = [dict(id='foot_'+s, body='foot', kind='foot', support='floor', assignment_evidence='analytical fixture') for s in ['l', 'r']]
    gold = WrenchSeries(t, f, moment, ref, np.ones(f.shape[:2], bool), np.ones(f.shape[:2], bool), desc)
    af, am = antialias_labels(gold, t[::8])
    np.testing.assert_allclose(af, f[::8], atol=1e-12)
    np.testing.assert_allclose(am, 0., atol=1e-12)


def test_projection_respects_given_inactive_state_allows_balance_residual_and_external_lock():
    k, cs = fixture()
    cs[1].active[:] = False
    cs[0].active[10] = False
    x, rotation, f, m, com = features(k, cs, 600., 1.7)
    mean = np.zeros(12)
    mean[1] = 0.25  # intentionally disagrees with required 1 BW
    model = RidgePrior(np.zeros(x.shape[1]), np.ones(x.shape[1]), mean, np.zeros((x.shape[1],12)), np.eye(12), dict(ridge=.1))
    config = next(c for c in grid() if c['ridge'] == .1 and c['mode'] == 'projection_only')
    pred, residual, _ = predict_fixed(model, x, k['times'], rotation, f, m, com, cs, 600., 1.7, config)
    np.testing.assert_array_equal(pred.force[:, 1], 0.)
    np.testing.assert_array_equal(pred.force[10], 0.)
    assert np.mean(residual[:, 1])/600. > .7
    assert pred.metadata['maximum_normalized_constraint_violation'] <= 1e-8
    with pytest.raises(ValueError, match='locked'):
        predict_fixed(model, x, k['times'], rotation, f, m, com, cs, 600., 1.7, config, dataset='opencap')


def test_learned_physical_wrench_prior_is_invariant_to_interior_vertex_subdivision():
    k, cs = fixture()
    x, rotation, f, m, com = features(k, cs, 600., 1.7)
    rng = np.random.default_rng(13)
    whitening = rng.normal(size=(12,12))+4*np.eye(12)
    target = np.array([.04,.4,.02,.02,.01,-.02,-.01,.6,.02,-.02,-.01,.02])
    model = RidgePrior(np.zeros(x.shape[1]),np.ones(x.shape[1]),target,np.zeros((x.shape[1],12)),whitening,dict(ridge=.1))
    config = next(c for c in grid() if c['ridge']==.1 and c['mode']=='soft_balance' and c['weight']==.1)
    a,_,_ = predict_fixed(model,x,k['times'],rotation,f,m,com,cs,600.,1.7,config)
    divided = [replace(c,vertices=np.concatenate([c.vertices,c.vertices.mean(axis=1)[:,None]],axis=1)) for c in cs]
    b,_,_ = predict_fixed(model,x,k['times'],rotation,f,m,com,divided,600.,1.7,config)
    np.testing.assert_allclose(a.force,b.force,atol=.002,rtol=2e-5)
    np.testing.assert_allclose(a.moment,b.moment,atol=.002,rtol=2e-5)
