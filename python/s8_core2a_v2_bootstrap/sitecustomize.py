"""Inherited Python-process boundary for X4.1 regression subprocesses."""
import os
if os.environ.get('X4_PROCESS_GUARD') == '1':
    from motiogen.evalkit.alignment.s8_core2a_v2_access import install_guard
    install_guard()
