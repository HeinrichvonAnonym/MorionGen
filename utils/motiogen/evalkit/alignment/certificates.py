"""Validate scoped A certificates against preregistered, content-bound checks.

Passing a numerical experiment is not a complete actor/source certificate.
The mandatory check set and granted observables come from the frozen contract,
not from whichever result fields happen to pass after an experiment.
"""
from __future__ import annotations
import json
from pathlib import Path
from .artifacts import verify_asset


def certificate_issues(binding,receipt):
    issues=[]
    if receipt.get('schema')!='osim-alignment-certificate-v1':
        return ['not_a_complete_A_certificate']
    if receipt.get('binding')!=binding:issues.append('certificate_binding_changed')
    if receipt.get('status')!='passed' or receipt.get('independent_validation') is not True:
        issues.append('certificate_not_accepted')
    if receipt.get('qualification_scope')!='complete_A_object':issues.append('partial_scope')
    if receipt.get('k_fit_used') is not False:issues.append('K_independence_not_established')
    ref=binding.get('acceptance_contract')
    if ref is None:return issues+['missing_preregistered_acceptance_contract']
    try:
        verify_asset(ref);contract=json.loads(Path(ref['path']).read_text())
    except (OSError,ValueError,TypeError,KeyError):return issues+['acceptance_contract_identity_or_format']
    if not isinstance(contract,dict):return issues+['invalid_acceptance_contract']
    if contract.get('engineering_threshold_status')=='pending_user_confirmation_after_distributions':
        issues.append('engineering_thresholds_not_user_confirmed')
    checks=contract.get('checks');grants=contract.get('grants')
    if (contract.get('schema')!='osim-alignment-acceptance-contract-v1'
            or not isinstance(checks,dict) or not checks
            or not isinstance(grants,list) or not grants):
        return issues+['invalid_acceptance_contract']
    if receipt.get('grants')!=grants:issues.append('observable_scope_changed')
    for name in contract.get('required_binding_assets', []):
        try:
            verify_asset(binding[name])
        except (OSError, ValueError, TypeError, KeyError):
            issues.append(name+':missing_or_changed_binding_asset')
    submitted=receipt.get('checks',{})
    if not isinstance(submitted,dict):return issues+['invalid_check_receipts']
    if set(submitted)!=set(checks):issues.append('mandatory_check_set_changed')
    for name,requirement in checks.items():
        evidence=submitted.get(name)
        if not isinstance(evidence,dict):issues.append(name+':missing');continue
        try:
            verify_asset(evidence['asset'])
            document=json.loads(Path(evidence['asset']['path']).read_text())
            claim=document['qualification_claims'][evidence['claim_id']]
        except (OSError,ValueError,TypeError,KeyError):issues.append(name+':evidence_identity_or_claim');continue
        if not isinstance(requirement,dict) or not isinstance(claim,dict):issues.append(name+':invalid_claim');continue
        if claim.get('status')!='passed' or claim.get('qualification')!='A_check':issues.append(name+':not_qualified')
        if claim.get('k_fit_used') is not False or claim.get('independent_reference') is not True:
            issues.append(name+':reference_not_independent')
        origins=requirement.get('reference_origins')
        if (not isinstance(origins,list) or not origins
                or claim.get('reference_class')!=requirement.get('reference_class')
                or not requirement.get('reference_class')
                or claim.get('reference_origin') not in origins):
            issues.append(name+':reference_class_or_origin')
        if claim.get('binding')!=binding:issues.append(name+':binding_changed')
    return issues
