#!/usr/bin/env python
"""Use the existing HTTP routes and unchanged HTML with the current-run reader."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
import osim_alignment_dashboard as server
from motiogen.evalkit.alignment.dashboard_closure import ClosureDashboard
if __name__=='__main__':
    server.Dashboard=ClosureDashboard
    server.main()
