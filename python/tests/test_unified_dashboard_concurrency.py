"""Concurrent readers share one live check, never a cross-refresh cache."""
from concurrent.futures import ThreadPoolExecutor, Future
from threading import Event, Lock

import pytest
from motiogen.evalkit.alignment import dashboard_closure as module


@pytest.mark.parametrize('failed', [False, True])
def test_overlap_shares_failure_or_isolated_results_and_next_call_rechecks(monkeypatch, failed):
    entered, joined, release = Event(), Event(), Event()

    class ObservedFuture(Future):
        def result(self, *args, **kwargs):
            joined.set()
            return super().result(*args, **kwargs)

    monkeypatch.setattr(module, 'Future', ObservedFuture)
    dashboard = module.ClosureDashboard.__new__(module.ClosureDashboard)
    dashboard._refresh_lock = Lock()
    dashboard._refresh_future = None
    calls = []

    def fresh():
        calls.append(1)
        entered.set()
        assert release.wait(5)
        if failed:
            raise ValueError('changed certificate')
        return {'sources': [{'passed': True}]}

    dashboard._read_snapshot = fresh
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(dashboard.snapshot)
        assert entered.wait(5)
        second = pool.submit(dashboard.snapshot)
        assert joined.wait(5)
        release.set()
        if failed:
            for future in (first, second):
                with pytest.raises(ValueError, match='changed certificate'):
                    future.result(timeout=5)
        else:
            a, b = first.result(timeout=5), second.result(timeout=5)
            a['sources'][0]['passed'] = False
            assert b['sources'][0]['passed'] is True
    assert len(calls) == 1
    # A later request must read again, including immediately after a failure.
    failed = False
    assert dashboard.snapshot()['sources'][0]['passed'] is True
    assert len(calls) == 2
