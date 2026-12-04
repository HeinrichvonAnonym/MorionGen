import os
if os.environ.get('X_TIP_TRACED')=='1':
    try:
        from x_tipping_access import install
        install()
        import opensim
        opensim.Logger.removeFileSink()
    except BaseException as exc:
        import sys
        sys.stderr.write('XTip bootstrap failed closed: '+repr(exc)+'\n')
        os._exit(78)
