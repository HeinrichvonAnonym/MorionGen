"""V2 unit gate with external caches and inherited access tracing."""
import os
from motiogen.evalkit.alignment.s8_core2a_v3_access import *
if __name__=='__main__':
    install_guard();import pytest
    dest=OUT/'tests'/os.environ.get('X4_TEST_RUN','unit_v1');dest.mkdir(exist_ok=False)
    raise SystemExit(pytest.main([str(ROOT/'python/tests/test_s8_core2a_v3.py'),'-q',
        '-o','cache_dir='+str(dest/'cache'),'--basetemp='+str(dest/'tmp'),
        '--log-file='+str(dest/'pytest.log'),'--junitxml='+str(dest/'results.xml')]))
