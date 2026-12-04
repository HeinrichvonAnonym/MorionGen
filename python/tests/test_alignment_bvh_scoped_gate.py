import copy
import json
from pathlib import Path
import pytest
from motiogen.evalkit.alignment.artifacts import write_new,asset
from motiogen.evalkit.alignment.scoped_bvh_certificates import scoped_issues,source_evidence_ok
from motiogen.evalkit.alignment.fixed_skeleton_features import DENIALS
from motiogen.evalkit.alignment.articulated import FixedSkeleton

ROOT=Path(__file__).resolve().parents[2]


def example(tmp_path):
    cref=asset(ROOT/'config/evalkit_osim_alignment_v1/bvh_public_binding_acceptance_v1.json');c=json.loads(Path(cref['path']).read_text())
    dummy=write_new(tmp_path/'identity.json',{'fixture':True})
    binding={'actor_id':'test/actor','acceptance_contract':cref,**{k:dummy for k in c['required_binding_assets']}}
    claims={n:{'status':'passed','qualification':'A_check','k_fit_used':False,'independent_reference':True,
        'reference_class':r['reference_class'],'reference_origin':r['reference_origins'][0],'binding':binding} for n,r in c['checks'].items()}
    e=write_new(tmp_path/'evidence.json',{'qualification_claims':claims})
    cert={'schema':'osim-alignment-certificate-v1','binding':binding,'status':'passed','independent_validation':True,
        'qualification_scope':'complete_A_object','scope':c['object_scope'],'grants':c['grants'],'k_fit_used':False,
        'checks':{n:{'asset':e,'claim_id':n} for n in claims},**DENIALS}
    return binding,cert


def test_scoped_pass_does_not_enable_k_or_load(tmp_path):
    b,c=example(tmp_path);assert scoped_issues(b,c)==[]
    for flag in DENIALS:
        wrong={**c,flag:True};assert 'unauthorized_scope:'+flag in scoped_issues(b,wrong)


def test_missing_rom_checks_wrong_identity_and_scope_fail(tmp_path):
    b,c=example(tmp_path)
    wrong=copy.deepcopy(c);del wrong['checks']['approved_ROM_asset_and_coverage'];assert scoped_issues(b,wrong)
    wrong=copy.deepcopy(c);wrong['binding']['actor_id']='different';assert scoped_issues(b,wrong)
    wrong=copy.deepcopy(c);wrong['grants'].append('anatomical_truth');assert scoped_issues(b,wrong)
    wrong=copy.deepcopy(c);wrong['scope']='all A';assert scoped_issues(b,wrong)


def test_native_fk_cannot_pass_with_missing_part_or_failed_geometry():
    base=ROOT/'develop_logs/test_runs/20261125_osim_admitted_actors'
    m=json.loads((base/'models_v3/index.json').read_text())['actors'][0]
    sk=FixedSkeleton.from_dict(json.loads(Path(m['receipt']['path']).read_text())['geometry'])
    v=json.loads((base/'validation_v4/index.json').read_text())['actors'][0]
    row=json.loads(Path(v['result']['path']).read_text());assert source_evidence_ok(row,sk)
    bad=copy.deepcopy(row);del bad['parts']['Head'];assert not source_evidence_ok(bad,sk)
    bad=copy.deepcopy(row);bad['recordings'][0]['fixed_geometry_passed']=False;assert not source_evidence_ok(bad,sk)
