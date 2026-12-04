"""Explicit, fixed K4 candidate bank with D-only whole-window selection."""
import json
from pathlib import Path
import shutil
import numpy as np
from .config import ROOT, digest
from .motion import load
from .candidate_quality import assess, choose
from . import candidate_eligibility, candidate_budget


def fit(run, work, mass, floor, settings, *, native_provider=None, fixed_model=None):
    from .k4_fitting import fit as fit_single
    import biomech
    pool_version,fit_version=('k4-candidate-pool-1','k4-fit-1') if fixed_model is None else ('k5-candidate-pool-1','k5-fit-1')
    if settings.get('version') != pool_version:
        raise ValueError('Unsupported candidate bank')
    if fixed_model is not None and native_provider is not None:
        raise ValueError('Frozen native providers are K4-only')
    candidates = settings['candidates']
    budget=settings.get('candidate_budget');candidate_budget.validate(budget)
    early=None
    if budget and not settings.get('selection_include_export_path',False):
        raise ValueError('Early acceptance requires actual exported-path diagnostics')
    if not candidates or any(not name.isidentifier() for name in candidates):
        raise ValueError('Candidate names must be identifiers')
    if any(c.get('version') != fit_version or c.get('export_clock') != 'native_multiple' for c in candidates.values()):
        raise ValueError('Candidate bank requires independent single fits with exact native knots')
    path_policy=settings.get('coordinated_export_variants')
    if path_policy is not None:
        if path_policy.get('version')!='fixed_native_anchors_v1':raise ValueError('Unknown composed export policy')
        if any(name+'__coordinated' in candidates for name in candidates):
            raise ValueError('Candidate name collides with a composed export variant')
    motion = load(run, settings.get('method'), config=ROOT/'config/evalkit_k4_20261117/input.json')
    key = {'inputs':motion.provenance['inputs'], 'config':settings, 'mass_kg':mass, 'floor_m':floor,
           'model_sha256':digest(biomech.MODEL),
           'implementation':{str(p.relative_to(Path(__file__).parent)):digest(p) for p in sorted(Path(__file__).parent.rglob('*.py'))},
           'input_config_sha256':digest(ROOT/'config/evalkit_k4_20261117/input.json'),
           'biomech_sha256':digest(biomech.__file__)}
    if native_provider is not None:key['frozen_native_provider']=native_provider.identity
    if fixed_model is not None:
        from .actor_prior.fitting import identity as actor_identity
        key['actor_prior']=actor_identity(fixed_model,motion.method)
    out = Path(work); out.mkdir(parents=True,exist_ok=True)
    receipt_path = out/'receipt.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt['key'] != key:
            raise ValueError('K4 candidate-bank cache identity changed; use a new output directory')
        with np.load(out/'fit.npz') as z:
            return {**{k:z[k] for k in z.files},'receipt':receipt}
    requirements=settings.get('candidate_requirements',{})
    candidate_eligibility.validate(candidates,requirements)
    qualities, failures, receipts, skipped, composed, eligibility, gate_failed = {}, {}, {}, {}, {}, {}, {}
    def record(name,folder,values):
        if values['receipt']['key']['inputs'] != key['inputs']:
            raise ValueError('Candidate input identity differs')
        head=None
        if (folder/'head_neck.npz').exists():
            with np.load(folder/'head_neck.npz') as z:head=z['head_relative_thorax']
        qualities[name]=assess(motion,values,head_rotation=head,thresholds=settings['selection_thresholds'],
                              include_export_path=settings.get('selection_include_export_path',False),
                              ranking_policy=settings.get('selection_policy','flat_v1'))
        receipts[name]=values['receipt']
        gate=values['receipt'].get('actor_prior_gate')
        if gate is not None and not gate['passed']:
            gate_failed[name]={k:gate.get(k) for k in ('model_invariant','model_contract_satisfied','trajectory_contract_satisfied','rom_sets_satisfied')}
    def accepts(name):
        # A hard-gate failure (contract, set membership) is D-only evidence; such candidates never qualify.
        return name not in gate_failed and candidate_budget.accepts(qualities[name],budget)
    for name, config in candidates.items():
        applicable,eligibility[name]=candidate_eligibility.assess(motion,name,candidates,requirements)
        if not applicable:
            skipped[name]=eligibility[name]
            continue
        folder = out/'candidates'/name
        try:
            candidate = dict(config, method=motion.method)
            extra = {} if fixed_model is None else {'fixed_model':fixed_model}
            values = (fit_single(run, folder, mass, floor, candidate, **extra) if native_provider is None else
                      native_provider(name,run,folder,mass,floor,candidate))
            record(name,folder,values)
            if accepts(name):
                early=name
                break
        except (ValueError,RuntimeError) as error:
            failures[name] = {'type':type(error).__name__,'message':str(error)}
            continue
        if path_policy is not None:
            if candidate.get('coordinated_path')==path_policy:
                composed[name]={'status':'already_uses_identical_policy'}
                continue
            variant=name+'__coordinated';destination=out/'candidates'/variant
            try:
                from .path_variant import build
                exported=build(motion,folder,destination,path_policy)
                record(variant,destination,exported)
                composed[name]={'status':'computed','variant':variant,'native_fit_recomputed':False}
                if accepts(variant):
                    early=variant
                    break
            except (ValueError,RuntimeError) as error:
                failures[variant]={'type':type(error).__name__,'message':str(error)}
                composed[name]={'status':'variant_failed','variant':variant,'base_candidate_retained':True}
    if not qualities:
        (out/'candidate_failures.json').write_text(json.dumps({'failures':failures,'inapplicable':skipped},indent=2)+'\n')
        raise RuntimeError('All candidates failed; see candidate_failures.json')
    eligible={n:q for n,q in qualities.items() if n not in gate_failed}
    selected = early if early is not None else choose(eligible or qualities)
    for source in (out/'candidates'/selected).iterdir():
        if source.name == 'receipt.json':
            continue
        destination = out/source.name
        if source.is_dir():
            shutil.copytree(source,destination,dirs_exist_ok=True)
        else:
            shutil.copyfile(source,destination)
    if fixed_model is not None:
        bodies={receipts[name].get('actor_prior_gate',{}).get('solve_model_body_digest') for name in receipts}
        if bodies!={key['actor_prior']['body_digest']}:
            raise ValueError('Candidates did not share the frozen actor model')
    selection = {'selected':selected,'qualities':qualities,'failures':failures,'inapplicable':skipped,
                 'composed_exports':composed,'eligibility':eligibility,
                 'gate_failed':gate_failed,'gate_rule':'hard-gate failures are excluded from selection unless every candidate failed',
                 'rule':('lexicographic: observed missing/failures, path missing/failures, observed worst/mean ratios, path worst/mean ratios, declaration order'
                         if settings.get('selection_policy')=='observed_then_path_v1' else
                         'lexicographic: missing supported observations, failed targets, worst normalized error, mean normalized error, declaration order'),
                 'qualification':'Input-fidelity selection only; independent R acceptance remains required',
                 'all_candidates_retained':True,'per_frame_switching':False,
                 'same_model_candidates':fixed_model is not None}
    if budget:
        selection['budget']={'policy':budget,'early_accepted':early,'full_pool_fallback':early is None,'all_computed_candidates_retained':True,
                             'all_declared_native_candidates_visited':len(eligibility)==len(candidates),
                             'unevaluated_export_variants':[n+'__coordinated' for n,c in candidates.items() if path_policy and c.get('coordinated_path')!=path_policy and n not in skipped and n+'__coordinated' not in qualities and n+'__coordinated' not in failures],
                             'unevaluated_native_candidates':[n for n in candidates if n not in qualities and n not in failures and n not in skipped],
                             'qualification':'Input-only scheduling, no R access; unevaluated candidates carry no accuracy claim'}
        if early is not None:selection['rule']='first declared candidate satisfying every supported input and exported-path metric with fixed margin'
    (out/'candidate_selection.json').write_text(json.dumps(selection,indent=2,allow_nan=False)+'\n')
    receipt = {**receipts[selected],'key':key,'version':settings['version'],
               'selected_candidate_key':receipts[selected]['key'],'candidate_selection':selection}
    receipt_path.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    with np.load(out/'fit.npz') as z:
        return {**{k:z[k] for k in z.files},'receipt':receipt}
