import time
from . import ROOT,read,asset,write_new,verify_asset,DEV_RUN


def run_tests(run):
    import pytest
    dest=run/('tests_'+str(time.time_ns()));dest.mkdir(exist_ok=False)
    source=ROOT/'python/tests/test_protocol_d_v2_phase2.py';target=dest/source.name
    with target.open('xb') as h:h.write(source.read_bytes())
    frozen=read(asset(DEV_RUN/'reproduction.json'))
    for r in frozen['orchestration']:verify_asset(r['source'])
    code=pytest.main(['-q','-p','no:cacheprovider','--basetemp',str(dest/'tmp'),'--rootdir',str(dest),'--confcutdir',str(dest),'--junitxml',str(dest/'results.xml'),str(target)])
    receipt=write_new(dest/'receipt.json',dict(exit_code=int(code),results=asset(dest/'results.xml'),source=asset(source),
        unchanged_Dev_45_tests=read(asset(DEV_RUN/'delivery.json'))['tests'],frozen_source_hashes_verified=len(frozen['orchestration'])))
    write_new(run/('test_receipt_'+str(time.time_ns())+'.json'),receipt)
    if code:raise RuntimeError('phase2_adapter_tests_failed')
