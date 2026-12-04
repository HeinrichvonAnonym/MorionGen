"""Serve the versioned metadata dashboard on isolated loopback port 8879."""
import sys
from pathlib import Path
ROOT=Path('/home/heinrich/MorionGen-k2-handoff')
sys.path.insert(0,str(ROOT/'python/scripts'))
from motiogen.evalkit.alignment.kx1_access import require_runtime
from motiogen.evalkit.alignment.dashboard_closure_v2 import FreezeDashboard
import osim_alignment_dashboard as server

if __name__=='__main__':
    require_runtime()
    args=sys.argv[1:]
    # Explicit pinned digest supports pre-commit offline acceptance; production
    # default uses the committed HEAD config bytes inside FreezeDashboard.
    trusted=None
    if '--config-sha256' in args:
        i=args.index('--config-sha256');trusted=args[i+1];del args[i:i+2]
    if '--port' not in args:args+=['--port','8879']
    if '--config' not in args:args+=['--config',str(ROOT/'config/evalkit_osim_alignment_v1/dashboard_closure_v2.json')]
    if args[args.index('--port')+1]=='8768':raise ValueError('old_8768_must_remain_untouched')
    sys.argv=[sys.argv[0],*args]
    server.Dashboard=lambda root,config:FreezeDashboard(root,config,trusted)
    server.main()
