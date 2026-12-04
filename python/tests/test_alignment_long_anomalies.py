import ast
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.optical_quality import initial_reasons
from motiogen.evalkit.alignment.optical_long_anomalies import calibrate_source_geometry,source_geometry_mask,GEOMETRY_EPISODE


def fixture():
    t=np.arange(480)/120.;names=['C7','T10','CLAV','STRN','single']
    sites=np.array([[0,.3,0],[0,0,0],[.15,.3,0],[.15,.05,0],[.5,0,0]])
    p=sites[None]+np.stack([t*.01,t*0,t*0],1)[:,None]
    cfg={'relative_change_guard':.25,'mad_multiplier':8.,'context_s':1.,'maximum_repair_endpoint_interval_s':.1}
    detector=calibrate_source_geometry([{'id':'cal1','points':p[:240],'times':t[:240]},
        {'id':'cal2','points':p[240:],'times':t[240:]}],names,{'thorax':names[:4],'sparse':[names[-1]]},cfg)
    return t,p,names,detector


def test_long_smooth_excursion_is_flagged_without_interpolation():
    t,p,names,det=fixture();bad=p.copy();bad[160:200,3,2]+=.35*np.sin(np.linspace(.05,np.pi-.05,40))
    old=initial_reasons(bad);result=source_geometry_mask(bad,t,names,old,det)
    assert result['added'][170:190,3].all() and not result['added'][:,:3].any()
    assert result['long_protected'].any() and not result['repair']['imputed'][result['long_protected']].any()
    np.testing.assert_array_equal(old,initial_reasons(bad))


def test_observation_before_occlusion_can_be_localized_without_two_sided_innovation():
    t,p,names,det=fixture();bad=p.copy();bad[170:175,3,2]+=.3;bad[175:210,3]=np.nan
    old=initial_reasons(bad);r=source_geometry_mask(bad,t,names,old,det)
    assert r['reasons'][174,3]&GEOMETRY_EPISODE and not r['repair']['imputed'][170:210,3].any()
    assert np.all(r['reasons'][old!=0]!=0)


def test_fast_whole_body_motion_and_moderate_surface_deformation_are_not_dirt():
    t,p,names,det=fixture();R=Rotation.from_rotvec(np.stack([t*3,t*.7,t*2],1)).as_matrix()
    moved=np.einsum('tij,tmj->tmi',R,p)+np.stack([np.sin(t*4),np.cos(t*5),t],1)[:,None]
    assert not source_geometry_mask(moved,t,names,initial_reasons(moved),det)['added'].any()
    small=p.copy();small[:,3,2]+=.02*np.sin(t*5)
    assert not source_geometry_mask(small,t,names,initial_reasons(small),det)['added'].any()


def test_sparse_or_persistent_layout_change_is_not_arbitrarily_assigned_to_bad_point():
    t,p,names,det=fixture();bad=p.copy();bad[150:180,4,2]+=.5
    assert not source_geometry_mask(bad,t,names,initial_reasons(bad),det)['added'].any()
    shifted=p.copy();shifted[:,3,2]+=.5
    r=source_geometry_mask(shifted,t,names,initial_reasons(shifted),det)
    assert r['gross_pair_incidence'].any() and not r['added'].any()


def test_short_interior_repair_remains_bounded_and_original_points_unchanged():
    t,p,names,det=fixture();bad=p.copy();bad[170:174,3,2]+=.35
    r=source_geometry_mask(bad,t,names,initial_reasons(bad),det)
    assert r['added'][170:174,3].all() and r['repair']['imputed'][170:174,3].all()
    np.testing.assert_allclose(r['repair']['points'][170:174,3],p[170:174,3],atol=1e-14)
    np.testing.assert_array_equal(r['repair']['points'][r['reasons']==0],bad[r['reasons']==0])


def test_detector_does_not_import_solver_model_or_read_residuals():
    path=Path(__file__).resolve().parents[2]/'utils/motiogen/evalkit/alignment/optical_long_anomalies.py'
    tree=ast.parse(path.read_text());imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    assert imports==['optical_quality']
    attrs={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)}
    assert not attrs&{'solve','least_squares','minimize','evaluate','compile_osim'}
