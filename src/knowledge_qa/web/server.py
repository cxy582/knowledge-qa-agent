"""零依赖 Web 服务：Python 标准库 HTTP 服务 + 单页前端。

只依赖已安装的 knowledge_qa 服务层，不需要 Flask / FastAPI / Streamlit。
启动：python -m knowledge_qa.cli dashboard
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import re
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote
from uuid import uuid4

from ..config import PROJECT_ROOT, settings
from ..ingestion.media import MEDIA_EXTS
from ..service import KnowledgeService

logger = logging.getLogger(__name__)

HTML_PATH = Path(__file__).with_name("index.html")
DOC_PAGE_PATH = Path(__file__).with_name("document.html")
MINDMAP_PAGE_PATH = Path(__file__).with_name("mindmap.html")
SAMPLE_NOTES = PROJECT_ROOT / "examples" / "sample_notes"

UPLOAD_EXTS = {".pdf", ".docx", ".doc", ".md", ".markdown", ".txt"}
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_FILES = 200
MAX_REQUEST_BYTES = 80 * 1024 * 1024
MAX_MEDIA_BYTES = 800 * 1024 * 1024  # 视频单文件上限；走流式写入，不进内存

_lock = threading.Lock()
_service: KnowledgeService | None = None


def _safe_relative_path(raw: str) -> str:
    """把浏览器给的相对路径清洗成安全的本地相对路径，杜绝路径穿越。"""
    parts: list[str] = []
    for part in str(raw or "").replace("\\", "/").split("/"):
        part = part.strip()
        if not part or part in (".", ".."):
            continue
        if ":" in part:  # 去掉 Windows 盘符，如 "C:"
            part = part.split(":")[-1]
        part = re.sub(r'[<>:"|?*\x00-\x1f]', "_", part)
        if part:
            parts.append(part)
    return "/".join(parts) or "upload.bin"


def save_uploads(files: list[dict]) -> list[Path]:
    """把前端上传的文件落到 data/raw/uploads/<批次>/，返回本次保存的文件路径。

    只返回本次文件，导入时不会把历史上传目录整个重扫一遍。
    """
    batch = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    root = settings.raw_dir / "uploads" / batch
    saved: list[Path] = []
    for item in files[:MAX_UPLOAD_FILES]:
        if not isinstance(item, dict):
            continue
        rel = _safe_relative_path(item.get("path") or item.get("name") or "")
        if Path(rel).suffix.lower() not in UPLOAD_EXTS:
            continue
        try:
            data = base64.b64decode(str(item.get("content") or ""))
        except (ValueError, TypeError):
            continue
        if not data or len(data) > MAX_FILE_BYTES:
            continue
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        saved.append(target)
    return saved


def save_streamed_media(handler: "DashboardHandler") -> Path:
    """流式接收浏览器上传的单个视频/音频文件，返回落盘路径。"""
    name = _safe_relative_path(unquote(handler.headers.get("X-File-Name", "")))
    rel = _safe_relative_path(unquote(handler.headers.get("X-Relative-Path", "")))
    if Path(name).suffix.lower() not in MEDIA_EXTS:
        raise ValueError("不支持的媒体格式，请上传视频或音频文件")
    remaining = int(handler.headers.get("Content-Length", 0))
    if not remaining or remaining > MAX_MEDIA_BYTES:
        raise ValueError(f"媒体文件需在 1MB ~ 800MB 之间（当前 {remaining} 字节）")

    batch = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    root = settings.raw_dir / "media" / "uploads" / batch
    target = root / rel if rel.endswith(Path(name).suffix.lower()) else root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as fh:
        while remaining > 0:
            chunk = handler.rfile.read(min(1 << 20, remaining))
            if not chunk:
                break
            fh.write(chunk)
            remaining -= len(chunk)
    if remaining:
        raise ValueError("媒体文件接收不完整，请重新上传")
    return target


def resolve_media_file(file_param: str) -> Path:
    """把 /media?file= 参数解析为 raw_dir 内的真实文件，杜绝路径穿越。"""
    rel = unquote(file_param or "").replace("\\", "/")
    root = settings.raw_dir.resolve()
    target = (root / rel).resolve()
    if rel.startswith("/") or not target.is_relative_to(root) or not target.is_file():
        raise FileNotFoundError("媒体文件不存在或无权访问")
    return target


def get_service() -> KnowledgeService:
    """全局单例：索引与 Agent 图只初始化一次，避免每次请求重新加载模型。"""
    global _service
    if _service is None:
        _service = KnowledgeService()
    return _service


class DashboardHandler(BaseHTTPRequestHandler):
    """处理静态页面与 3 个 JSON 接口。"""

    server_version = "KnowledgeQA/0.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # 静默访问日志；异常由 logger.exception 单独记录
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: dict, status: int = 200) -> None:
        self._send(
            status,
            json.dumps(data, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_REQUEST_BYTES:
            return {"error": "请求体过大（上限 80MB），请分批导入"}
        raw = self.rfile.read(length) if length else b"{}"
        try:
            value = json.loads(raw.decode("utf-8") or "{}")
            return value if isinstance(value, dict) else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {}

    # ---------- GET ----------

    def do_GET(self) -> None:  # noqa: N802
        path, _, query = self.path.partition("?")
        if path in ("/", "/index.html"):
            try:
                self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            except OSError as exc:
                self._json({"error": f"界面文件缺失: {exc}"}, 500)
            return

        if path in ("/doc", "/document.html"):
            try:
                self._send(200, DOC_PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
            except OSError as exc:
                self._json({"error": f"文档查看页缺失: {exc}"}, 500)
            return

        if path in ("/mindmap", "/mindmap.html"):
            try:
                self._send(200, MINDMAP_PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
            except OSError as exc:
                self._json({"error": f"思维导图页缺失: {exc}"}, 500)
            return

        if path == "/api/document":
            name = parse_qs(query).get("name", [""])[0]
            try:
                document = get_service().document(name)
                if not document.get("found"):
                    self._json({"error": "知识库中没有这篇文档"}, 404)
                else:
                    self._json(document)
            except Exception as exc:  # noqa: BLE001
                logger.exception("读取文档失败")
                self._json({"error": str(exc)}, 500)
            return

        if path == "/api/status":
            try:
                self._json(get_service().stats())
            except Exception as exc:  # noqa: BLE001
                logger.exception("读取知识库状态失败")
                self._json({"error": str(exc)}, 500)
            return

        if path == "/api/health":
            self._json({"ok": True})
            return

        if path == "/api/graph":
            try:
                self._json(get_service().knowledge_graph())
            except Exception as exc:  # noqa: BLE001
                logger.exception("构建知识图谱失败")
                self._json({"error": str(exc)}, 500)
            return

        if path == "/api/mindmap":
            name = parse_qs(query).get("name", [""])[0]
            try:
                data = get_service().mindmap(name)
                if not data.get("found"):
                    self._json({"error": "知识库中没有这篇文档"}, 404)
                else:
                    self._json(data)
            except Exception as exc:  # noqa: BLE001
                logger.exception("构建单文档思维导图失败")
                self._json({"error": str(exc)}, 500)
            return

        if path == "/media":
            try:
                target = resolve_media_file(parse_qs(query).get("file", [""])[0])
                size = target.stat().st_size
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                start, end = 0, size - 1
                status = 200
                range_header = self.headers.get("Range", "")
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
                if match:
                    if match.group(1):
                        start = int(match.group(1))
                    if match.group(2):
                        end = min(int(match.group(2)), size - 1)
                    if start > end or start >= size:
                        self._send(416, b"", ctype)
                        return
                    status = 206
                length = end - start + 1
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "private, max-age=3600")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                with target.open("rb") as fh:
                    fh.seek(start)
                    left = length
                    while left > 0:
                        chunk = fh.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (FileNotFoundError, ValueError):
                self._json({"error": "媒体文件不存在"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass  # 浏览器拖动进度条时主动断开旧连接，属正常现象
            except Exception as exc:  # noqa: BLE001
                logger.exception("读取媒体文件失败")
                self._json({"error": str(exc)}, 500)
            return

        self._json({"error": "not found"}, 404)

    # ---------- POST ----------

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]

        # 视频文件走流式上传：不能先读 JSON，否则会把二进制体消耗掉
        if path == "/api/media/upload":
            try:
                target = save_streamed_media(self)
                with _lock:
                    service = get_service()
                    result = service.import_media(
                        paths=[target],
                        model_size=self.headers.get("X-ASR-Model") or None,
                        language=self.headers.get("X-ASR-Language") or None,
                        rebuild=False,
                    )
                    stats = service.stats()
                self._json({"ok": True, "saved": 1, **result, "stats": stats})
            except (ValueError, FileNotFoundError) as exc:
                self._json({"error": str(exc)}, 400)
            except Exception as exc:  # noqa: BLE001
                logger.exception("视频上传转写失败")
                self._json({"error": str(exc)}, 500)
            return

        payload = self._read_json()
        if payload.get("error"):
            self._json({"error": payload["error"]}, 413)
            return

        if path == "/api/media/url":
            url = str(payload.get("url") or "").strip()
            if not url:
                self._json({"error": "请填写视频链接"}, 400)
                return
            try:
                with _lock:
                    service = get_service()
                    result = service.import_media(
                        urls=[url],
                        model_size=payload.get("model_size") or None,
                        language=payload.get("language") or None,
                        rebuild=bool(payload.get("rebuild")),
                    )
                    stats = service.stats()
                self._json({"ok": True, **result, "stats": stats})
            except Exception as exc:  # noqa: BLE001
                logger.exception("视频链接转写失败")
                self._json({"error": str(exc)}, 500)
            return

        if path == "/api/transcript/import":
            name = str(payload.get("name") or "").strip()
            if not name:
                self._json({"error": "转写稿需要名称"}, 400)
                return
            try:
                with _lock:
                    service = get_service()
                    result = service.import_transcript(
                        name=name,
                        segments=payload.get("segments"),
                        text=payload.get("text"),
                        source_url=payload.get("source_url"),
                        media_path=payload.get("media_path"),
                        duration=payload.get("duration"),
                        language=payload.get("language") or "zh",
                        rebuild=bool(payload.get("rebuild")),
                    )
                    stats = service.stats()
                self._json({"ok": True, **result, "stats": stats})
            except Exception as exc:  # noqa: BLE001
                logger.exception("转写稿注入失败")
                self._json({"error": str(exc)}, 500)
            return

        if path == "/api/upload":
            files = payload.get("files") or []
            if not files:
                self._json({"error": "没有收到文件"}, 400)
                return
            try:
                saved_paths = save_uploads(files)
                if not saved_paths:
                    self._json(
                        {"error": "没有可导入的文档，支持 PDF / Word / Markdown / TXT"},
                        400,
                    )
                    return
                with _lock:
                    service = get_service()
                    imported = service.import_sources(
                        paths=[str(p) for p in saved_paths],
                        rebuild=bool(payload.get("rebuild")),
                    )
                    stats = service.stats()
                self._json(
                    {
                        "ok": True,
                        "saved": len(saved_paths),
                        "imported": imported,
                        "stats": stats,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("上传导入失败")
                self._json({"error": str(exc)}, 500)
            return

        if path == "/api/rename":
            old_name = str(payload.get("old_name") or "")
            new_name = str(payload.get("new_name") or "")
            try:
                with _lock:
                    service = get_service()
                    result = service.rename_source(old_name, new_name)
                    stats = service.stats()
                self._json({"ok": True, **result, "stats": stats})
            except (ValueError, FileNotFoundError) as exc:
                self._json({"error": str(exc)}, 400)
            except Exception as exc:  # noqa: BLE001
                logger.exception("文档重命名失败")
                self._json({"error": str(exc)}, 500)
            return

        if path == "/api/compare":
            question = str(payload.get("question", "")).strip()
            if not question:
                self._json({"error": "问题不能为空"}, 400)
                return
            try:
                self._json(get_service().compare(question))
            except Exception as exc:  # noqa: BLE001
                logger.exception("跨文档对比失败")
                self._json({"error": str(exc)}, 500)
            return

        if path == "/api/ask":
            question = str(payload.get("question") or "").strip()
            if not question:
                self._json({"error": "问题不能为空"}, 400)
                return
            try:
                with _lock:
                    result = get_service().ask(
                        question, web_fallback=bool(payload.get("web_fallback", True))
                    )
                self._json(
                    {
                        "status": result.status,
                        "answer": result.answer,
                        "message": result.message,
                        "citations": result.citations,
                        "debug": result.debug,
                        "elapsed_ms": result.elapsed_ms,
                        "source": result.source,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("问答失败")
                self._json({"error": str(exc)}, 500)
            return

        if path == "/api/import":
            try:
                use_sample = bool(payload.get("sample"))
                with _lock:
                    service = get_service()
                    count = service.import_sources(
                        paths=[] if use_sample else (payload.get("paths") or []),
                        urls=[] if use_sample else (payload.get("urls") or []),
                        notes_folder=(
                            str(SAMPLE_NOTES) if use_sample
                            else (payload.get("notes") or None)
                        ),
                        rebuild=True if use_sample else bool(payload.get("rebuild")),
                    )
                    stats = service.stats()
                self._json({"ok": True, "imported": count, "stats": stats})
            except Exception as exc:  # noqa: BLE001
                logger.exception("导入失败")
                self._json({"error": str(exc)}, 500)
            return

        self._json({"error": "not found"}, 404)


def run_server(
    host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True
) -> None:
    """启动可视化界面（阻塞，Ctrl+C 停止）。"""
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    url = f"http://{host}:{port}/"
    print(f"✓ 知识库可视化界面已启动：{url}")
    print("  Ctrl+C 停止服务")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.server_close()
