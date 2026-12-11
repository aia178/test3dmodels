"""Lightweight local HTTP server for the RoomFit NextGen 3D Digital Twin viewer (100% offline, zero CDN)."""
from __future__ import annotations

import http.server
import mimetypes
import socketserver
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "experiments" / "out" / "user_sample_1208"
THREE_DIR = REPO / "web" / "node_modules" / "three"

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("application/json", ".json")


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        raw_path = self.path.split("?", 1)[0]
        if raw_path in ("/", "/index.html", "/viewer.html"):
            target = OUT_DIR / "viewer.html"
        elif raw_path.startswith("/files/"):
            rel = raw_path[len("/files/"):].lstrip("/")
            target = (OUT_DIR / rel).resolve()
            if not str(target).startswith(str(OUT_DIR.resolve())):
                self.send_error(403); return
        elif raw_path.startswith("/three/"):
            rel = raw_path[len("/three/"):].lstrip("/")
            target = (THREE_DIR / rel).resolve()
            if not str(target).startswith(str(THREE_DIR.resolve())):
                self.send_error(403); return
        else:
            self.send_error(404); return

        if not target.is_file():
            self.send_error(404); return
        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".glb":
            ctype = "model/gltf-binary"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:
        pass


if __name__ == "__main__":
    port = 8799
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), Handler) as httpd:
        print(f"RoomFit NextGen 3D Viewer serving at http://127.0.0.1:{port}/", flush=True)
        httpd.serve_forever()
