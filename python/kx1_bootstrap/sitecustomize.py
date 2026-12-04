"""Install KX1 access policy and disable native logging before any model read."""
import os
if os.environ.get('X4_PROCESS_GUARD') == '1':
    from motiogen.evalkit.alignment.kx1_access import install_guard
    install_guard()
    import opensim
    opensim.Logger.removeFileSink()
