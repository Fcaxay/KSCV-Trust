# -*- coding: utf-8 -*-
"""KSCV-Trust：资源受限场景下可信知识增强推理平台。

启动：
    python app.py
然后打开 http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import unquote, urlparse

from backend.services import (
    AutoDriveService,
    FewShotService,
    KGSearchService,
    LowResourceService,
    MedicalService,
    build_overview,
)

PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "static"
VERSION = "1.0.0"

# 初始化一次，后续请求复用
KG = KGSearchService()
MEDICAL = MedicalService()
FEWSHOT = FewShotService()
RAG = LowResourceService()
AUTO = AutoDriveService()
OVERVIEW = build_overview(KG, MEDICAL, FEWSHOT, RAG, AUTO)


class Handler(BaseHTTPRequestHandler):
    server_version = "KSCVTrust/1.0"

    # ------------------------------------------------------------------ utils
    def _send(self, status: int, body: bytes, content_type: str, cache: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def send_error_json(self, message: str, status: int = 400) -> None:
        self.send_json({"ok": False, "error": message}, status)

    def _json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ValueError("请求体不是合法 JSON") from exc

    def log_message(self, fmt: str, *args) -> None:  # noqa: D401
        # 保持终端清爽；需要排查时再打开。
        if self.path.startswith("/api/health"):
            return
        super().log_message(fmt, *args)

    # ------------------------------------------------------------------ GET
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path == "/api/health":
                self.send_json(
                    {
                        "ok": True,
                        "service": "KSCV-Trust",
                        "version": VERSION,
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "modules": ["auto", "medical", "kg", "fewshot", "rag"],
                    }
                )
                return
            if path == "/api/overview":
                self.send_json(OVERVIEW)
                return
            if path == "/api/kg/questions":
                self.send_json({"questions": KG.list_questions(), "metadata": KG.metadata()})
                return
            if path == "/api/medical/meta":
                self.send_json(MEDICAL.metadata())
                return
            if path == "/api/fewshot/summary":
                self.send_json(FEWSHOT.summary())
                return
            if path == "/api/rag/summary":
                self.send_json(RAG.summary())
                return
            if path == "/api/rag/cases":
                self.send_json({"cases": RAG.list_cases()})
                return
            if path.startswith("/api/rag/case/"):
                qid = path.rsplit("/", 1)[-1]
                self.send_json(RAG.case(qid))
                return
            if path == "/api/auto/meta":
                self.send_json(AUTO.metadata())
                return
            if path.startswith("/api/"):
                self.send_error_json("接口不存在", 404)
                return

            # 静态文件：URL 统一以 /static/ 开头，实际文件位于 static/ 目录下
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
            else:
                rel = path.lstrip("/") or "index.html"
            candidate = (STATIC_DIR / rel).resolve()
            if STATIC_DIR.resolve() not in candidate.parents and candidate != STATIC_DIR.resolve():
                self.send_error_json("禁止访问", 403)
                return
            if not candidate.is_file():
                # 单页应用：未知路径回退到 index.html
                candidate = (STATIC_DIR / "index.html").resolve()
            content_type = mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
            if candidate.suffix == ".js":
                content_type = "application/javascript; charset=utf-8"
            elif candidate.suffix == ".css":
                content_type = "text/css; charset=utf-8"
            elif candidate.suffix == ".html":
                content_type = "text/html; charset=utf-8"
            self._send(200, candidate.read_bytes(), content_type, cache=True)
        except Exception as exc:  # noqa: BLE001
            self.send_error_json(f"服务器内部错误: {exc}", 500)

    # ------------------------------------------------------------------ POST
    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._json_body()
            if path == "/api/kg/search":
                result = KG.search(body.get("qid", ""), body.get("algo", "hybrid"))
                self.send_json(result)
                return
            if path == "/api/medical/diagnose":
                result = MEDICAL.diagnose(body.get("symptoms", []))
                self.send_json(result)
                return
            if path == "/api/auto/diagnose":
                result = AUTO.diagnose(body.get("scenario_id"), body.get("facts"))
                self.send_json(result)
                return
            self.send_error_json("接口不存在", 404)
        except KeyError as exc:
            self.send_error_json(str(exc), 404)
        except ValueError as exc:
            self.send_error_json(str(exc), 400)
        except Exception as exc:  # noqa: BLE001
            self.send_error_json(f"服务器内部错误: {exc}", 500)


def main() -> None:
    parser = argparse.ArgumentParser(description="KSCV-Trust 可信知识增强推理平台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print("=" * 68)
    print("KSCV-Trust 已启动")
    print(f"本地访问：{url}")
    print("按 Ctrl+C 结束。")
    print("=" * 68)
    if args.open:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
