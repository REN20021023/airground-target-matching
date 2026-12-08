#!/usr/bin/env python3
"""AirGround-Align Studio v6.0 — Zero-Dependency Multi-Dataset Python B/S HTTP Server.

Exposes REST APIs (supporting Griffin-25m 7-scene, Griffin-25m Official Unseen val, and
Real-World V2U4Real/val) and serves the HTML5/Canvas/SVG interactive workbench.
"""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from engine import AlignStudioEngine, DATASET_CATALOG

STATIC_DIR = Path(__file__).resolve().parent / 'static'


def make_handler(engine: AlignStudioEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            pass

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path, content_type: str) -> None:
            raw = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ('/', '/index.html'):
                self._send_file(STATIC_DIR / 'index.html', 'text/html; charset=utf-8')
            elif parsed.path == '/api/health':
                self._send_json(HTTPStatus.OK, {
                    'status': 'ok',
                    'service': 'AirGround-Align Studio',
                    'version': '6.0.0',
                    'config_digest': engine.config_digest,
                    'n_datasets': len(DATASET_CATALOG),
                    'n_scenes': len(engine.scenes),
                    'n_total_frames': sum(len(engine.order[s]) for s in engine.scenes),
                    'n_catalog_scenes': sum(d['n_scenes'] for d in DATASET_CATALOG),
                    'n_catalog_frames': sum(d['n_frames'] for d in DATASET_CATALOG),
                })
            elif parsed.path == '/api/datasets':
                self._send_json(HTTPStatus.OK, {'datasets': engine.list_datasets()})
            elif parsed.path == '/api/scenes':
                ds = qs.get('dataset', ['griffin25m_7scenes'])[0]
                try:
                    self._send_json(HTTPStatus.OK, {'dataset': ds, 'scenes': engine.list_scenes(ds)})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            elif parsed.path == '/api/runs':
                self._send_json(HTTPStatus.OK, {'runs': engine.list_runs(limit=40)})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {'error': f'Not found: {parsed.path}'})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get('Content-Length', '0'))
            try:
                body = json.loads(self.rfile.read(length).decode('utf-8')) if length else {}
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {'error': f'Invalid JSON: {exc}'})
                return

            try:
                ds = str(body.get('dataset', 'griffin25m_7scenes'))
                if parsed.path == '/api/run_frame':
                    res = engine.run_frame(
                        scene=str(body.get('scene', engine.scenes[0])),
                        frame_idx=int(body.get('frame_idx', 0)),
                        dx=float(body.get('dx', 0.0)),
                        dy=float(body.get('dy', 0.0)),
                        yaw_deg=float(body.get('yaw_deg', 0.0)),
                        include_baselines=bool(body.get('include_baselines', True)),
                        log_db=bool(body.get('log_db', True)),
                        dataset=ds,
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif parsed.path == '/api/run_sequence':
                    res = engine.run_sequence(
                        scene=str(body.get('scene', engine.scenes[0])),
                        dx=float(body.get('dx', 0.0)),
                        dy=float(body.get('dy', 0.0)),
                        yaw_deg=float(body.get('yaw_deg', 0.0)),
                        jitter_xy=float(body.get('jitter_xy', 0.0)),
                        jitter_yaw=float(body.get('jitter_yaw', 0.0)),
                        idswap_prob=float(body.get('idswap_prob', 0.0)),
                        abrupt_switch=bool(body.get('abrupt_switch', False)),
                        eta=float(body.get('eta', 1.0)),
                        seed=int(body.get('seed', 42)),
                        log_db=bool(body.get('log_db', True)),
                        dataset=ds,
                    )
                    self._send_json(HTTPStatus.OK, res)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {'error': f'Not found: {parsed.path}'})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description='AirGround-Align Studio v6.0 B/S Server')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    engine = AlignStudioEngine()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f'AirGround-Align Studio v6.0 listening on http://{args.host}:{args.port} (digest={engine.config_digest})')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
