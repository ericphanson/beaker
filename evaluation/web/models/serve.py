"""Serves a directory on 127.0.0.1: serve.py PORT isolated|plain DIRECTORY OUT_DIRECTORY

"isolated" sends the headers that a page needs to use threads (COOP and COEP). POST /save/NAME writes the body to OUT_DIRECTORY.
"""

import http.server
import os
import sys

port, isolated, root, out = (
    int(sys.argv[1]),
    sys.argv[2] == "isolated",
    sys.argv[3],
    sys.argv[4],
)


class H(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
        ".bin": "application/octet-stream",
    }

    def __init__(s, *a, **k):
        super().__init__(*a, directory=root, **k)

    def end_headers(s):
        if isolated:
            s.send_header("Cross-Origin-Opener-Policy", "same-origin")
            s.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            s.send_header("Cross-Origin-Resource-Policy", "same-origin")
        s.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(s):
        name = os.path.basename(s.path)
        data = s.rfile.read(int(s.headers["Content-Length"]))
        open(os.path.join(out, name), "wb").write(data)
        s.send_response(200)
        s.send_header("Content-Length", "0")
        s.end_headers()

    def log_message(s, *a):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
