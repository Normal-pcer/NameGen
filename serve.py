#!/usr/bin/env python3
"""极简本地静态服务器：用于本地预览 web/ 下的 GenName 网页版。

用法：
    python serve.py [port]          # 默认端口 8000
然后浏览器打开 http://localhost:8000/

说明：网页版通过 fetch 加载模型权重(onnx/json)，必须通过 http 访问，
直接双击打开 index.html(file://) 会被浏览器拦截。
"""

import http.server
import socketserver
import os

PORT = int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 8000
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def guess_type(self, path):
        if path.endswith(".js") or path.endswith(".mjs"):
            return "text/javascript"
        if path.endswith(".json"):
            return "application/json"
        if path.endswith(".onnx"):
            return "application/octet-stream"
        return super().guess_type(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        print(f"Serving {ROOT}  ->  http://localhost:{PORT}/")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n已停止")
