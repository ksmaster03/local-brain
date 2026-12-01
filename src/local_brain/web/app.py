"""FastAPI: หน้าเว็บเดียว + JSON API + SSE สำหรับสรุปด้วย LLM

ความปลอดภัย (เอกสารส่วนตัว):
- TrustedHostMiddleware รับเฉพาะ Host ที่เป็น loopback (กัน DNS rebinding อ่านผลค้นหาจากเว็บอื่น)
  `local-brain serve --host ...` ตั้ง env LOCAL_BRAIN_ALLOWED_HOSTS ให้เอง
- POST /api/ingest ต้องมี header X-Local-Brain (บังคับ CORS preflight → เว็บอื่นยิง CSRF ไม่ได้)
- /api/search, /api/ask, /api/ingest ปฏิเสธ Sec-Fetch-Site: cross-site (เว็บอื่นใช้ fetch no-cors
  บังคับให้เครื่องโหลด LLM/ค้นได้ แม้จะอ่านผลไม่ได้)
- /api/ask รับ model เฉพาะรุ่นเล็กที่กำหนด (กันโหลดโมเดลใหญ่จนเกินงบ RAM 8 GB)
- หน้าเว็บใส่ข้อความเอกสารลง DOM ด้วย textContent เท่านั้น
"""

from __future__ import annotations

import collections
import importlib
import json
import os
import threading
import time
from collections.abc import AsyncIterator
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import anyio
import anyio.to_thread
import httpx
import pymysql
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from local_brain import answer
from local_brain import search as search_mod
from local_brain.cli import (
    check_ollama,
    friendly_error,
    gather_stats,
    report_dict,
    result_dict,
)
from local_brain.config import settings
from local_brain.ollama import OllamaError
from local_brain.store import SeekDBUnavailable, Store

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_HOSTS = "127.0.0.1,localhost,[::1]"
# รุ่นที่รู้ว่าอยู่ในงบ RAM 8 GB — นอกจากนี้อนุญาตเฉพาะ cfg.ollama.llm
# chinda-qwen3-4b: แม่นที่สุดใน eval แต่ช้า (~2.9 GB, median ~27 วินาทีบน CPU)
SMALL_LLMS = frozenset({"qwen3.5:2b", "qwen3.5:0.8b", "qwen3:1.7b", "iapp/chinda-qwen3-4b"})

app = FastAPI(title="local-brain", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=[h.strip() for h in os.environ.get("LOCAL_BRAIN_ALLOWED_HOSTS", DEFAULT_HOSTS).split(",")],
)


@lru_cache(maxsize=1)
def get_store() -> Store:
    """Store ตัวเดียวทั้งแอป (ensure_schema ครั้งเดียว)"""
    return Store(settings())


async def _service_error(request: Request, exc: Exception) -> JSONResponse:
    """seekdb/Ollama ล่ม → 503 พร้อมข้อความไทยบอกวิธีแก้"""
    return JSONResponse({"detail": friendly_error(exc)}, status_code=503)


for _exc_type in (SeekDBUnavailable, OllamaError, httpx.HTTPError, pymysql.err.OperationalError):
    app.add_exception_handler(_exc_type, _service_error)


# ---------------------------------------------------------------------------
# page + status
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


def _reject_cross_site(sec_fetch_site: str | None) -> None:
    """เบราว์เซอร์ส่ง Sec-Fetch-Site มาเสมอ — cross-site = เว็บอื่นสั่งให้เรียก (ไม่มี header = curl/สคริปต์ ยอมให้ผ่าน)"""
    if (sec_fetch_site or "").strip().lower() == "cross-site":
        raise HTTPException(403, "ปฏิเสธคำขอจากเว็บไซต์อื่น — เปิดจากหน้า local-brain โดยตรง")


def allowed_models() -> frozenset[str]:
    return SMALL_LLMS | {settings().ollama.llm}


def _seekdb_ok() -> bool:
    return get_store().ping()


def _ollama_ok() -> bool:
    return check_ollama(settings())["ok"]


@app.get("/health")
def health() -> JSONResponse:
    seekdb, ollama = _seekdb_ok(), _ollama_ok()
    body = {"ok": seekdb and ollama, "seekdb": seekdb, "ollama": ollama}
    return JSONResponse(body, status_code=200 if body["ok"] else 503)


@app.get("/api/stats")
def api_stats() -> dict:
    return gather_stats(settings(), get_store())


# ---------------------------------------------------------------------------
# search (เร็ว ไม่ใช้ LLM)
# ---------------------------------------------------------------------------
@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=1, max_length=500),
    mode: Literal["hybrid", "vector", "fulltext"] = "hybrid",
    k: int = Query(8, ge=1, le=50),
    sec_fetch_site: str | None = Header(None),
) -> dict:
    _reject_cross_site(sec_fetch_site)
    t0 = time.perf_counter()
    resp = search_mod.search(q, mode=mode, k=k, store=get_store())
    timings = dict(resp.timings_ms)
    timings["total"] = round((time.perf_counter() - t0) * 1000)
    return {
        "query": resp.query,
        "mode": mode,
        "query_tokens": resp.query_tokens,
        "results": [result_dict(n, r) for n, r in enumerate(resp.results, start=1)],
        "timings": timings,
    }


# ---------------------------------------------------------------------------
# ask (SSE) — answer.ask เป็น generator แบบ blocking → เดินทีละ event ใน worker thread
# ---------------------------------------------------------------------------
def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


_END = object()


async def _ask_events(q: str, model: str | None) -> AsyncIterator[str]:
    it = None
    try:
        it = await anyio.to_thread.run_sync(lambda: answer.ask(q, model=model))
        while True:
            ev = await anyio.to_thread.run_sync(next, it, _END)
            if ev is _END:
                break
            if ev.kind == "sources":
                yield _sse("sources", {"sources": ev.sources})
            elif ev.kind == "text":
                yield _sse("text", {"text": ev.text})
            elif ev.kind == "done":
                yield _sse("done", {"stats": ev.stats})
    except Exception as exc:  # noqa: BLE001 — ส่งเป็น event ให้หน้าเว็บแสดง
        yield _sse("error", {"message": friendly_error(exc)})
    finally:
        if it is not None and hasattr(it, "close"):
            # client ตัดการเชื่อมต่อ → ปิด generator (ปิด stream ไป Ollama) โดยไม่โดน cancel ซ้ำ
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(it.close)


@app.get("/api/ask")
def api_ask(
    q: str = Query(..., min_length=1, max_length=1000),
    model: str | None = Query(None, max_length=100),
    sec_fetch_site: str | None = Header(None),
) -> StreamingResponse:
    _reject_cross_site(sec_fetch_site)
    if model and model not in allowed_models():
        raise HTTPException(
            400, f"ไม่อนุญาตโมเดล {model!r} — ใช้ได้เฉพาะ {', '.join(sorted(allowed_models()))}"
        )
    return StreamingResponse(
        _ask_events(q, model or None),
        media_type="text/event-stream; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# ingest (background thread ทีละงาน)
# ---------------------------------------------------------------------------
class IngestJob:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.report: dict | None = None
        self.error: str | None = None
        self.progress: collections.deque[str] = collections.deque(maxlen=50)

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "running": self.running,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "report": self.report,
                "error": self.error,
                "progress": list(self.progress),
            }

    def try_start(self) -> bool:
        with self.lock:
            if self.running:
                return False
            self.running = True
            self.started_at, self.finished_at = time.time(), None
            self.report, self.error = None, None
            self.progress.clear()
        threading.Thread(target=self._run, name="local-brain-ingest", daemon=True).start()
        return True

    def _on_progress(self, line: str) -> None:
        with self.lock:
            self.progress.append(str(line))

    def _run(self) -> None:
        report: dict | None = None
        error: str | None = None
        try:
            ingest = importlib.import_module("local_brain.ingest")
            report = report_dict(ingest.run(full=False, on_progress=self._on_progress))
        except Exception as exc:  # noqa: BLE001
            error = friendly_error(exc)
        with self.lock:
            self.report, self.error = report, error
            self.running = False
            self.finished_at = time.time()


ingest_job = IngestJob()


@app.post("/api/ingest", status_code=202)
def api_ingest_start(
    x_local_brain: str | None = Header(None),
    sec_fetch_site: str | None = Header(None),
) -> JSONResponse:
    _reject_cross_site(sec_fetch_site)
    if not x_local_brain:
        return JSONResponse({"detail": "ต้องเรียกจากหน้าเว็บ local-brain (ขาด header X-Local-Brain)"}, 403)
    if not ingest_job.try_start():
        return JSONResponse({"detail": "กำลังอัปเดตคลังข้อมูลอยู่แล้ว", **ingest_job.status()}, 409)
    return JSONResponse(ingest_job.status(), 202)


@app.get("/api/ingest")
def api_ingest_status() -> dict:
    return ingest_job.status()
