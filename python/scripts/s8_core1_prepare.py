"""Preregister X3 source identities and settings before force/closure scoring."""
from pathlib import Path
import json
import os
from motiogen.evalkit.alignment.s8_core1_access import (
    ROOT, OUT, PRIOR, ACTORS, ANTHRO, FLAGS, asset, read, write, source_root,
    require_actor, install_guard)


def main():
    denied = install_guard()
    reg = read(PRIOR/'registration.json')
    policy = read(ROOT/'config/evalkit_osim_alignment_v1/han_optical_protocol_v2_1.json')
    registry_path = ROOT/'config/evalkit_osim_alignment_v1/han_kxdev_k_actor_registry_v1.json'
    registry = read(registry_path)
    actors = []; rows = []; preserved = [asset(registry_path), asset(PRIOR/'registration.json')]
    for actor in ACTORS:
        sid = require_actor(actor)
        entry = next(a for a in registry['actors'] if a['actor_id'] == actor)
        freeze = read(entry['freeze']); original = next(a for a in reg['actors'] if a['actor_id']==actor)
        rule = next(a for a in policy['actors'] if a['actor_id']==actor)
        run = read(PRIOR/('han__'+sid)/'solve/result.json')
        states = {r['motion_id']: r for r in map(read, run['records'])}
        source_rows = {r['motion']: r for r in (read(m['record']) for m in original['motions'])}
        files = sorted(source_root(actor).rglob('*.c3d'))
        if len(files) != rule['original_count']: raise ValueError('source_denominator_changed')
        for path in files:
            motion = path.stem; m = states.get(motion); s = source_rows.get(motion)
            ref = asset(path)
            if s:
                if ref['sha256'] != s['source']['sha256'] or ref['path'] != s['source']['path']:
                    raise ValueError('source_identity_changed')
            action = motion.split('_',2)[2].rsplit('_', 1)[0]
            if action.endswith(tuple('_'+str(i) for i in range(1,10))): action=action.rsplit('_',1)[0]
            family = ('static' if action in ('static','idling') else 'walk' if action=='walk' else
                      'squat' if action in ('squat','chair') else 'jump' if action in ('jumpingjack','hopping','balletsmalljump') else 'other')
            row = dict(actor_id=actor, motion_id=motion, action=action, family=family, source=ref,
                source_bytes=path.stat().st_size, original_alias_candidate=motion.removesuffix('_full'),
                k_disposition='retained' if m else 'quarantined' if motion in rule['quarantined_motions'] else 'unscored_nonisomorphic',
                states=m['states'] if m else None, expected_frames=m['frames'] if m else None)
            rows.append(row); preserved.append(ref)
            if m: preserved.append(m['states'])
        provenance = PRIOR/('han__'+sid)/'calibration_geometry/parameter_sources.json'
        actors.append(dict(actor_id=actor, freeze=entry['freeze'], model=freeze['model'],
            geometry_provenance=asset(provenance), mass_kg=ANTHRO[actor][0], height_m=ANTHRO[actor][1],
            source_mapping=original['source_mapping']))
        preserved.extend(freeze['immutable_assets']); preserved.append(entry['freeze'])
    cfg = read(ROOT/'config/evalkit_osim_alignment_v1/s8_core1_protocol_v1.json')
    if len(rows)!=253 or sum(r['states'] is not None for r in rows)!=245 or sum(r['expected_frames'] or 0 for r in rows)!=936416:
        raise ValueError('frozen_denominator_changed')
    write(OUT/'registration.json',dict(schema='s8-core1-registration-v1',protocol=asset(ROOT/'config/evalkit_osim_alignment_v1/s8_core1_protocol_v1.json'),
        baseline=cfg['baseline'],actors=actors,records=rows,
        source_files=253,reference_records=245,reference_frames=936416,**FLAGS))
    write(OUT/'preserved_inputs.json',dict(assets=list({r['path']:r for r in preserved}.values()),sealed_assets_rehashed=False))
    import opensim, numpy, scipy
    opensim.Logger.removeFileSink()
    write(OUT/'environment.json',dict(python=os.sys.executable,opensim=opensim.GetVersionAndDate(),numpy=numpy.__version__,scipy=scipy.__version__,
        threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')},sealed_denials=denied))
    print('Registered 253 C3D files; 245 frozen references / 936416 frames',flush=True)


if __name__=='__main__': main()
