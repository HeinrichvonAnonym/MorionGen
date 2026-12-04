"""Verify all signed KX1 assets before the one-time Track A opening receipt."""
from datetime import datetime,timezone
import os
import sys
import numpy
import scipy
import opensim
from motiogen.evalkit.alignment.kx2a_access import ROOT,OUT,AUTH_SHA,SIGNED,read,write,asset
from motiogen.evalkit.alignment.core.kx1_freeze import verify_manifest
from kx1_freeze import reader,git_bytes

if __name__=='__main__':
    if os.environ['KX2A_MODE']!='preflight':raise RuntimeError('preflight_mode_required')
    if (OUT/'protocol/opening.json').exists():raise RuntimeError('single_opening_already_recorded')
    m=read(ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json')
    proof=verify_manifest(m,reader,git_bytes)
    if proof['verified_assets']!=946:raise ValueError('frozen_denominator')
    proof.update(signed_hashes=SIGNED,authorization_sha256=AUTH_SHA,
        checked_at=datetime.now(timezone.utc).isoformat(),source_actor_payloads_opened=0)
    if (OUT/'protocol/frozen_preflight.json').exists():
        old=read(OUT/'protocol/frozen_preflight.json')
        if any(old[k]!=proof[k] for k in ('verified_assets','asset_set_sha256','signed_hashes','authorization_sha256')):raise ValueError('preflight_retry_content_changed')
        ref=asset(OUT/'protocol/frozen_preflight.json')
    else:ref=write(OUT/'protocol/frozen_preflight.json',proof)
    env=dict(python=sys.executable,python_version=sys.version,opensim=opensim.GetVersionAndDate(),numpy=numpy.__version__,scipy=scipy.__version__,
        threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    if not opensim.GetVersion().startswith('4.6-'):raise ValueError('OpenSim_4_6_required')
    write(OUT/'environment.json',env)
    write(OUT/'protocol/opening.json',dict(authorized_track='A',authorization_sha256=AUTH_SHA,
        opening_timestamp=datetime.now(timezone.utc).isoformat(),frozen_preflight=ref,
        Track_B_opened=False,scientific_runs_started=0,only_immutable_authorized_assets_verified=True))
    print('Track A opening authorized after 946-asset verification:',ref,flush=True)
