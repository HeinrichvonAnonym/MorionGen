"""Read-only dashboard validation uses the production fail-closed gates."""
import json
from pathlib import Path

import pytest

from motiogen.evalkit.alignment.dashboard_closure import ClosureDashboard, HandoffEvidenceReader
from motiogen.evalkit.alignment.core._io import asset, write_new

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'config/evalkit_osim_alignment_v1/dashboard_closure_v1.json'


def test_actual_dashboard_has_two_gates_and_preserves_original_denominators():
    # The harness symlinks the registered configuration; evidence belongs to
    # that real worktree, while writable pytest fixtures remain in the harness.
    d = ClosureDashboard(CONFIG.resolve().parents[2], CONFIG).snapshot()
    assert not d['A_qualified'] and not d['k2_0_allowed']
    assert d['handoff']['source_admitted_count'] == 25
    assert d['handoff']['target_ready_count'] == 0
    assert d['handoff']['baseline_scoped_passed'] == 8
    bvh = next(s for s in d['sources'] if s['id'] == 'collaborate_bvh')
    andy = next(s for s in d['sources'] if s['id'] == 'andy_optical')
    assert sum(a['k2_0_scoped_allowed'] for a in bvh['actors']) == 16
    assert sum(a['k2_0_scoped_allowed'] for a in andy['actors']) == 9
    assert andy['counts']['registered'] == 13 and andy['counts']['retained'] == 10
    assert andy['counts']['excluded'] == 3 and andy['motions']['original'] == 195
    assert not next(a for a in andy['actors'] if a['actor_id'] == 'andy/5124')['k2_0_scoped_allowed']
    assert all(b['scoped_binding_passed'] for b in d['baselines'])


def test_frozen_reader_rehashes_even_when_size_and_mtime_are_preserved(tmp_path):
    import os
    reader = HandoffEvidenceReader(tmp_path, tmp_path, 'run')
    ref = write_new(tmp_path/'evidence.json', {'passed': 1})
    reader.read(ref); p = Path(ref['path']); st = p.stat()
    p.write_text(p.read_text().replace('1','0')); os.utime(p, ns=(st.st_atime_ns,st.st_mtime_ns))
    with pytest.raises(ValueError, match='Frozen evidence identity changed'):
        reader.read(ref)
    with pytest.raises(ValueError, match='outside'):
        reader.read('/etc/passwd')


@pytest.mark.parametrize('missing', [True, False])
def test_missing_or_tampered_contract_never_returns_an_allowed_snapshot(tmp_path, missing):
    cfg = json.loads(CONFIG.read_text())
    p = tmp_path/'contract.json'
    original = Path(cfg['handoff']['contract']['path'])
    p.write_bytes(original.read_bytes()); cfg['handoff']['contract'] = asset(p)
    if missing:
        p.unlink()
    else:
        p.write_bytes(p.read_bytes()+b' ')
    # Config must belong to the registered current worktree root.
    cfg_path = tmp_path/'dashboard.json'; cfg_path.write_text(json.dumps(cfg))
    dashboard = ClosureDashboard(tmp_path, cfg_path)
    with pytest.raises(ValueError):
        dashboard._handoff({'baselines': [], 'sources': []}, cfg['handoff'])
