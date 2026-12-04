#!/usr/bin/env python
"""Serve the read-only A progress dashboard on loopback."""
from __future__ import annotations
import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'utils'))
from motiogen.evalkit.alignment.dashboard import Dashboard


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'config/evalkit_osim_alignment_v1/dashboard_v1.json')
    p.add_argument('--port', type=int, default=8768)
    p.add_argument('--snapshot', type=Path)
    args = p.parse_args()
    dashboard = Dashboard(ROOT, args.config)
    if args.snapshot:
        from motiogen.evalkit.alignment.artifacts import write_new
        write_new(args.snapshot, dashboard.snapshot())
        return
    html = ROOT / 'utils/motiogen/evalkit/alignment/dashboard.html'

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                if path in ('/', '/index.html'):
                    template=html.read_bytes()
                    payload=template.replace(b'__DASHBOARD_VERSION__',sha256(template).hexdigest().encode())
                    content_type='text/html; charset=utf-8'
                elif path == '/api/status':
                    snapshot=dashboard.snapshot()
                    snapshot['dashboard_version']=sha256(html.read_bytes()).hexdigest()
                    payload = json.dumps(snapshot, ensure_ascii=False, allow_nan=False).encode()
                    content_type = 'application/json; charset=utf-8'
                elif path.startswith('/evidence/'):
                    payload, content_type = dashboard.evidence(path.removeprefix('/evidence/')), 'text/plain; charset=utf-8'
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(payload)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.end_headers()
                self.wfile.write(payload)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.send_error(503, 'Evidence temporarily unavailable')
                print(type(exc).__name__, str(exc), flush=True)

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    # Populate stable evidence links before serving a previously opened evidence
    # tab; users need not visit /api/status first after a monitor restart.
    try:
        dashboard.snapshot()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print('Initial evidence snapshot unavailable:', type(exc).__name__, str(exc), flush=True)
    print(f'http://127.0.0.1:{args.port}/', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
