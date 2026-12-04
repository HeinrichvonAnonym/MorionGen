import copy
import numpy as np
import pytest
from motiogen.evalkit.alignment.artifacts import asset,write_new
from pathlib import Path
from motiogen.evalkit.alignment.articulated import compile_osim
from motiogen.evalkit.alignment.observation_mapping import rebase_joint_tree
from motiogen.evalkit.alignment.source_observations import NativeObservationMap


def fixture(tmp_path):
    definition={'tree':{'names':['root','shoulder','head'],'parents':[-1,0,0],'root':0},
        'segments':[{'name':n,'points':{'site':{'pos_b_m':[.13,.07,.2]},'other':{'pos_b_m':[-.1,.04,.05]}}} for n in ['root','shoulder','head']]}
    a=np.array([[0,0,0],[.2,.3,.1],[0,.1,.6]]);b=np.array([[0,0,0],[.03,-.04,.01],[0,0,.05]])
    skeleton,maps,sites=rebase_joint_tree(definition,a,b)
    model=compile_osim(skeleton,tmp_path/'actor.osim',actor_id='a',geometry_evidence={'status':'candidate'},diagnostic_candidate=True,world_up='Z',landmarks=sites)
    mapping=write_new(tmp_path/'map.json',{'actor_id':'a','source_to_OSIM_body':dict(zip(definition['tree']['names'],maps.tolist())),'landmarks_in_OSIM_frames':sites})
    return definition,model['model'],mapping


def test_mapping_retains_nonzero_segment_translations_without_adding_K_freedom(tmp_path):
    definition,model,mapping=fixture(tmp_path);m=NativeObservationMap('a',model,mapping,definition)
    rng=np.random.default_rng(57);q=rng.normal(size=(20,3,4));q/=np.linalg.norm(q,axis=-1,keepdims=True)
    p=rng.normal(size=(20,3,3))
    out=m.transport(q,p);check=m.independent_point_check(q,p,out)
    assert check['passed'];assert out['K_degrees_of_freedom_added']==0
    assert not out['K_coordinates_solved'];assert not out['A_qualified']
    assert asset(model['path'])==model
    changed=copy.deepcopy(out);changed['point_m'][:,2:,0]+=.001
    assert not m.independent_point_check(q,p,changed)['passed']
    changed=copy.deepcopy(out);changed['point_m']*=1000
    assert not m.independent_point_check(q,p,changed)['passed']
    changed=copy.deepcopy(out);changed['point_m']=changed['point_m'][...,[0,2,1]]
    assert not m.independent_point_check(q,p,changed)['passed']


def test_wrong_actor_or_geometry_cannot_reuse_frozen_local_map(tmp_path):
    definition,model,mapping=fixture(tmp_path)
    with pytest.raises(ValueError):NativeObservationMap('other',model,mapping,definition)
    bad=copy.deepcopy(definition);bad['segments'][1]['points']['site']['pos_b_m'][0]+=.006
    with pytest.raises(ValueError):NativeObservationMap('a',model,mapping,bad)
    wrong=tmp_path/'wrong_actor.osim'
    text=Path(model['path']).read_text()
    import re
    wrong.write_text(re.sub('declared_actor_[0-9a-f]+','declared_actor_wrong',text))
    with pytest.raises(ValueError):NativeObservationMap('a',asset(wrong),mapping,definition)
    bad=copy.deepcopy(definition);del bad['segments'][2]['points']['site']
    with pytest.raises(ValueError):NativeObservationMap('a',model,mapping,bad)


def test_additional_source_sites_require_explicit_shared_actor_bundle(tmp_path):
    import xml.etree.ElementTree as ET
    import json
    definition,model,mapping=fixture(tmp_path)
    tree=ET.parse(model['path']);objects=tree.getroot().find('.//MarkerSet/objects')
    marker=ET.SubElement(objects,'Marker',{'name':'head__optical_HEAD'})
    ET.SubElement(marker,'socket_parent_frame').text='/bodyset/head'
    ET.SubElement(marker,'location').text='.11 .12 .13'
    common=tmp_path/'common.osim';tree.write(common);common=asset(common)
    optical=write_new(tmp_path/'optical.json',{'actor_id':'a','native_mapping':mapping,
        'attachments':{'HEAD':{'body':'head'}},'local_sites_m':{'HEAD':[.11,.12,.13]}})
    bundle=write_new(tmp_path/'bundle.json',{'actor_id':'a','model':common,'native_mapping':mapping,'optical_mapping':optical})
    with pytest.raises(ValueError):NativeObservationMap('a',common,mapping,definition)
    adapter=NativeObservationMap('a',common,mapping,definition,bundle)
    assert len(adapter.site_names)==6 and adapter.observation_bundle==bundle
    passive=NativeObservationMap('a',common,mapping,definition,model_observation_bundle=bundle)
    assert passive.site_names==adapter.site_names and passive.observation_bundle is None
    q=np.zeros((2,3,4));q[...,0]=1.;p=np.zeros((2,3,3))
    observed=passive.transport(q,p)
    assert observed['model_observation_bundle']==bundle and observed['observation_bundle'] is None
    assert observed['observation_source']=='andy_xsens:MVNX'
    assert passive.independent_point_check(q,p,observed)['passed']
    with pytest.raises(ValueError):NativeObservationMap('a',common,mapping,definition,bundle,model_observation_bundle=bundle)
    wrong=json.loads(Path(bundle['path']).read_text());wrong['actor_id']='b'
    wrong=write_new(tmp_path/'wrong_bundle.json',wrong)
    with pytest.raises(ValueError):NativeObservationMap('a',common,mapping,definition,wrong)
    tree.getroot().find('.//Marker[@name="head__optical_HEAD"]/location').text='.12 .12 .13'
    changed=tmp_path/'changed.osim';tree.write(changed);changed=asset(changed)
    wrong=json.loads(Path(bundle['path']).read_text());wrong['model']=changed
    wrong=write_new(tmp_path/'changed_bundle.json',wrong)
    with pytest.raises(ValueError):NativeObservationMap('a',changed,mapping,definition,wrong)


def test_additional_mapping_cannot_change_model_or_revive_excluded_source(tmp_path):
    from motiogen.evalkit.alignment.source_observations import bind_mapping_evidence
    import json
    _,model,native=fixture(tmp_path)
    candidate=write_new(tmp_path/'candidate.json',{'actor_id':'a','model':model,'mapping':native})
    index=write_new(tmp_path/'index.json',{'actors':[{'actor_id':'a','result':candidate}]})
    mapping=write_new(tmp_path/'point_map.json',{'actor_id':'a','model':model,'native_mapping':native})
    result={'actor_id':'a','model':model,'mapping':mapping,'source_admission':{'decision':'admit'}}
    evidence=write_new(tmp_path/'evidence.json',result)
    source=write_new(tmp_path/'source.json',{'actors':[{'actor_id':'a','result':evidence}]})
    bind_mapping_evidence(Path(index['path']),Path(source['path']),'andy_xsens:C3D',tmp_path/'bound')
    updated=json.loads((tmp_path/'bound/a.json').read_text())
    assert updated['model']==model and not updated['A_qualified']
    assert updated['source_mappings']=={'andy_xsens:MVNX':native,'andy_xsens:C3D':mapping}
    for label,changes in [('excluded',{'source_admission':{'decision':'exclude'}}),
                          ('wrong_model',{'model':native})]:
        bad=write_new(tmp_path/(label+'.json'),{**result,**changes})
        source=write_new(tmp_path/(label+'_index.json'),{'actors':[{'actor_id':'a','result':bad}]})
        with pytest.raises(ValueError):
            bind_mapping_evidence(Path(index['path']),Path(source['path']),'andy_xsens:C3D',tmp_path/(label+'_bound'))
