"""Serve the Cascade Hunters lab on loopback only."""

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "/": ("index.html", "text/html"),
    "/lab.css": ("lab.css", "text/css"),
    "/lab.js": ("lab.js", "text/javascript"),
    "/request.js": ("request.js", "text/javascript"),
    "/plots.js": ("plots.js", "text/javascript"),
}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        port = self.server.server_port
        if self.headers.get("Host") not in (f"localhost:{port}", f"127.0.0.1:{port}"):
            return self.send_error(403)
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            return self.send_error(403)
        if self.path in ASSETS:
            name, mime = ASSETS[self.path]
            body = (ROOT / "lab" / name).read_bytes()
        else:
            # The matcher builds large shared banks lazily. Serialize access to them.
            with self.server.data_lock:
                try:
                    data = self.dataset()
                    if data is None:
                        return self.send_error(404)
                    body = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
                except (OSError, KeyError, ValueError) as error:
                    self.log_error("Unavailable local data: %s", error)
                    return self.send_error(503)
            mime = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def dataset(self):
        lab = self.server.lab
        if self.path == "/samples":
            return lab.samples()
        if self.path == "/wong":
            if self.server.wong is None:
                self.server.wong = self.server.load_wong()
            return self.server.wong
        match self.path.split("/"):
            case ["", "compare", sample] if sample in lab.samples():
                return lab.compare(sample)
            case ["", "compare", sample, name] if sample in lab.samples():
                if name in lab.templates():
                    return lab.models(sample, name)
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data/cascade-hunters-1f0c22f"))
    sys.path.insert(0, str(ROOT / "src"))
    from lab_data import LabData
    from lab_wong import load_wong

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.data_lock = Lock()
        server.lab = LabData()
        server.wong = None
        server.load_wong = load_wong
        print("Preparing the pe_2659 comparison on CPU…", flush=True)
        server.lab.compare("pe_2659")
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
