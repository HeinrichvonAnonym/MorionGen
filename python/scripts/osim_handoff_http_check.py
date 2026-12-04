#!/usr/bin/env python
"""Actual HTTP, evidence links, tamper recovery and served-page script checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'develop_logs/test_runs/20261127_a_to_k_contract_and_baselines'


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run-name', required=True)
    args = p.parse_args()
    if Path(args.run_name).name != args.run_name:
        p.error('run-name must be one directory name')
    folder = OUT/args.run_name; folder.mkdir(exist_ok=False)
    cfg = json.loads((ROOT/'config/evalkit_osim_alignment_v1/dashboard_closure_v1.json').read_text())
    raw = Path(cfg['handoff']['contract']['path']).read_bytes()
    contract = folder/'contract.json'; contract.write_bytes(raw)
    cfg['handoff']['contract']['path'] = str(contract)
    config = folder/'dashboard.json'; config.write_text(json.dumps(cfg, indent=2)+'\n')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    base = 'http://127.0.0.1:'+str(port)
    with (folder/'server.log').open('x') as log:
        proc = subprocess.Popen(['bash', str(ROOT/'scripts/run_k2_handoff.sh'),
            str(ROOT/'python/scripts/osim_alignment_dashboard_closure.py'),
            '--config', str(config), '--port', str(port)], cwd=folder, stdout=log, stderr=subprocess.STDOUT)
        def get(path):
            with urlopen(base+path, timeout=40) as response:
                return response.status, response.read()
        try:
            deadline = time.monotonic()+45
            while True:
                try:
                    status, data = get('/api/status'); break
                except URLError:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise
                    time.sleep(.2)
            snapshot = json.loads(data)
            assert status == 200 and snapshot['handoff']['source_admitted_count'] == 25
            assert snapshot['handoff']['target_ready_count'] == 0 and snapshot['handoff']['baseline_scoped_passed'] == 8
            assert not snapshot['A_qualified'] and not snapshot['k2_0_allowed']
            (folder/'snapshot.json').write_bytes(data)
            status, html = get('/'); assert status == 200
            (folder/'served.html').write_bytes(html)
            links = {}
            def visit(value):
                if isinstance(value, dict):
                    if str(value.get('url', '')).startswith('/evidence/'):
                        links[value['url']] = value['sha256']
                    for v in value.values(): visit(v)
                elif isinstance(value, list):
                    for v in value: visit(v)
            visit(snapshot)
            results = []
            for path, digest in links.items():
                status, payload = get(path)
                assert status == 200 and hashlib.sha256(payload).hexdigest() == digest
                results.append({'url': path, 'status': status, 'sha256': digest})
            rejection = []
            for change in ['tampered', 'missing']:
                if change == 'tampered': contract.write_bytes(raw+b' ')
                else: contract.unlink()
                try:
                    get('/api/status'); raise AssertionError('Invalid evidence retained admission')
                except HTTPError as error:
                    assert error.code == 503
                    rejection.append({'case': change, 'status': error.code})
                contract.write_bytes(raw)
                status, data = get('/api/status')
                assert status == 200 and json.loads(data)['handoff']['source_admitted_count'] == 25
            env = dict(os.environ, DASHBOARD_HTML=str(folder/'served.html'), DASHBOARD_SNAPSHOT=str(folder/'snapshot.json'))
            with (folder/'page_tests.log').open('x') as page_log:
                node = subprocess.run(['node', '--test', str(ROOT/'python/tests/test_alignment_dashboard_refresh.cjs')],
                    cwd=folder, env=env, stdout=page_log, stderr=subprocess.STDOUT)
            assert node.returncode == 0
            (folder/'result.json').write_text(json.dumps({'home_status': 200, 'api_status': 200,
                'evidence_links': results, 'fail_closed': rejection, 'recovery_status': 200,
                'node_exit_code': node.returncode, 'browser_screenshot_performed': False,
                'only_sandbox_contract_copy_mutated': True}, indent=2)+'\n')
        finally:
            proc.terminate(); proc.wait(timeout=10)


if __name__ == '__main__':
    main()
