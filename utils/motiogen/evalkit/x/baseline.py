"""R + measured/source-processed X baseline, with reference and status receipts."""
import json
from pathlib import Path
import time

import numpy as np

from .common import identity, save_json
from .opensim_io import export_loads, inverse_dynamics, reference_kinematics
from .wrench import WrenchSeries, required_wrench
from .storage import write_motion


def run(source, output, differentiation='five_point_polynomial'):
    source = Path(source); output = Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError('Preserve baseline versions; use a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    receipt = json.loads((source/'source.receipt.json').read_text())
    k = reference_kinematics(source/'source_kinematic_model.osim', source/'source_kinematics.mot')
    np.savez_compressed(output/'reference_kinematics.npz',**k)
    with np.load(source/'source_fk.npz', allow_pickle=False) as fk:
        common = [n for n in k['body_names'] if n in fk['body_names']]
        if not common: raise ValueError('Source and exported reference have no common bodies')
        ki = [list(k['body_names']).index(n) for n in common]; si = [list(fk['body_names']).index(n) for n in common]
        com_error = float(np.max(np.linalg.norm(k['centers'][:,ki]-fk['centers'][:,si], axis=-1)))
        origin_error = float(np.max(np.linalg.norm(k['origins'][:,ki]-fk['origins'][:,si], axis=-1)))
        rotation_error = float(np.max(np.abs(k['rotations'][:,ki]-fk['rotations'][:,si])))
        absent = [dict(body=str(n), source_xml_mass_kg=float(k['masses'][i])) for i,n in enumerate(k['body_names']) if n not in fk['body_names']]
    fk_check = dict(com_max_m=com_error, origin_max_m=origin_error, rotation_max_abs=rotation_error,
        compared_bodies=[str(n) for n in common], source_parser_omitted_bodies=absent,
        convention='Retain all source OpenSim XML bodies and declared couplers; never silently drop omitted mass to match B3D header')
    save_json(output/'fk_check.json', fk_check)
    if max(com_error, origin_error, rotation_error) > 1e-5:
        raise ValueError('Source/OpenSim export FK mismatch; reference is not certified')
    force, moment, com = required_wrench(k['times'], k['centers'], k['rotations'], k['masses'], k['inertias_body'], k['gravity'],differentiation)
    measured = WrenchSeries.load(source/'upstream_body_loads.npz')
    if not np.allclose(k['times'], measured.times, rtol=0, atol=1e-7):
        raise ValueError('Local reference/load clocks differ')
    rf = force - measured.force.sum(axis=1)
    rm = moment - measured.about(com[:,None]).sum(axis=1)
    source_complete = np.array([s.endswith('.notMissingGRF') for s in receipt['source_missing_grf_reasons']])
    bw = float(k['masses'].sum()*np.linalg.norm(k['gravity']))
    np.savez_compressed(output/'closure.npz', times=k['times'], required_force=force, required_moment=moment,
                        com=com, residual_force=rf, residual_moment=rm,
                        differentiation_edge_mask=np.isin(np.arange(len(force)), [0,1,len(force)-2,len(force)-1]))
    _, xml = export_loads(measured, output/'loads')
    resolved = output/'resolved_id_coordinates.mot'
    write_motion(resolved, k['times'], list(k['coordinate_names']), k['resolved_coordinates_rad_m'])
    itimes, labels, id_values = inverse_dynamics(source/'source_kinematic_model.osim', resolved,
        xml, output/'id', (k['times'][0], k['times'][-1]))
    result = dict(status='diagnostic_not_qualified', formal_qualification=receipt['formal_qualification'],
        source_blockers=receipt['blockers'], source_layer=measured.metadata['layer'], fk_check=fk_check,
        frames=len(force), model_mass_kg=float(k['masses'].sum()), header_mass_kg=receipt['header_mass_kg'],
        normalization=dict(bw_N=bw,basis='fixed source model weight, diagnostic only; formal BW uses independent subject metadata'),
        force_closure_vector_rms_bw=float(np.sqrt(np.mean(np.sum(rf**2,axis=1)))/bw),
        moment_closure_vector_rms_Nm=float(np.sqrt(np.mean(np.sum(rm**2,axis=1)))),
        source_labeled_complete_frames=int(source_complete.sum()),
        source_labeled_complete_force_rms_bw=float(np.sqrt(np.mean(np.sum(rf[source_complete]**2,axis=1)))/bw) if source_complete.any() else None,
        source_labeled_complete_label_is_not_independent_qualification=True,
        id_rows=len(itimes), id_columns=labels, id_finite=bool(np.isfinite(id_values).all()),
        motion_processing=dict(pass_type=receipt.get('reference_processing_type','KINEMATICS'),
            source_filter=receipt.get('source_processing_metadata'),time_basis=receipt['times_scope'],
            no_new_filtering=True,no_mass_fitting=True,differentiation=differentiation),
        identity=identity(), elapsed_s=time.monotonic()-started,
        conclusion='This checks export and execution only. It does not certify time alignment, source per-foot GT or prediction accuracy.')
    save_json(output/'baseline.json', result); return result
