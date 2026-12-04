"""External-only fresh test run, under the production guard and strace wrapper."""
from motiogen.evalkit.alignment.s8_core2a_access import ROOT,OUT,install_guard
import os
if __name__=='__main__':
    install_guard();import pytest
    dest=OUT/'tests'/os.environ.get('X4_TEST_RUN','unit_v1');dest.mkdir(exist_ok=False)
    raise SystemExit(pytest.main([str(ROOT/'python/tests/test_s8_core2a.py'),'-q','-o','cache_dir='+str(dest/'cache'),
        '--basetemp='+str(dest/'tmp'),'--log-file='+str(dest/'pytest.log'),'--junitxml='+str(dest/'results.xml')]))
