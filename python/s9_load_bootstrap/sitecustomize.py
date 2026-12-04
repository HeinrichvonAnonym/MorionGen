"""Inherited X5 process guard and native logger suppression before model reads."""
import os
if os.environ.get('X4_PROCESS_GUARD') == '1':
    from motiogen.evalkit.alignment.s9_load_access import install_guard
    install_guard()
    import opensim
    opensim.Logger.removeFileSink()
