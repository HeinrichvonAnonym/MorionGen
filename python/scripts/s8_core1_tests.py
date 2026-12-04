"""Guarded X3 tests; all generated fixtures/caches are on external storage."""
import os
import sys
from motiogen.evalkit.alignment.s8_core1_access import ROOT, OUT, install_guard, write


if __name__=='__main__':
    denied=install_guard()
    import opensim
    opensim.Logger.removeFileSink()
    import pytest
    dest=OUT/'tests'/os.environ.get('X3_TEST_RUN','unit_v2');dest.mkdir(exist_ok=False)
    code=pytest.main([str(ROOT/'python/tests/test_s8_core1.py'),'-q',
        '-o','cache_dir='+str(dest/'cache'), '--basetemp='+str(dest/'tmp'),
        '--junitxml='+str(dest/'unit.xml'), *sys.argv[1:]])
    # Deliberate rejection cases execute in separate children and do not touch
    # real sealed paths. Their nonzero-attempt counters must not be conflated
    # with a successful payload open.
    write(dest/'unit_result.json',dict(exit_code=code,unexpected_parent_denials=denied))
    sys.exit(code)
