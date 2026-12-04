"""Disable the OpenSim file sink before any actor/model is opened."""
import os
if os.environ.get('X4_PROCESS_GUARD')=='1':
    try:
        from motiogen.evalkit.alignment.kx2b_access import install_guard
        install_guard()
        import opensim
        opensim.Logger.removeFileSink()
        if os.environ.get('KX2B_MODE')!='preflight':
            # The stage-level preflight precedes the one-time opening. Each
            # subsequent interpreter also rechecks the complete signed set
            # before its requested script can open an actor or run a solver.
            import json
            from motiogen.evalkit.alignment.kx2b_access import ROOT,OUT,AUTH_SHA,SIGNED,read
            from motiogen.evalkit.alignment.core.kx1_freeze import verify_manifest
            from kx1_freeze import reader,git_bytes
            proof=verify_manifest(read(ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json'),reader,git_bytes)
            if proof['verified_assets']!=946:raise ValueError('startup_frozen_denominator')
            with (OUT/'logs/startup_verification.jsonl').open('a') as f:
                f.write(json.dumps(dict(pid=os.getpid(),trace=os.environ.get('X4_CURRENT_TRACE'),authorization_sha256=AUTH_SHA,signed_hashes=SIGNED,**proof))+'\n')
    except BaseException as exc:
        import sys
        sys.stderr.write('KX2B bootstrap failed closed: '+repr(exc)+'\n')
        os._exit(78)
