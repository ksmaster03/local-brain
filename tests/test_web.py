"""เว็บ API — ไม่แตะ seekdb/Ollama จริง (monkeypatch ทั้งหมด)"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
import types

import pytest
from fastapi.testclient import TestClient

from local_brain import answer
from local_brain import search as search_mod
from local_brain.answer import AnswerEvent
from local_brain.ollama import OllamaError
from local_brain.search import Result, SearchResponse
from local_brain.store import Hit, SeekDBUnavailable
from local_brain.web import app as web


class FakeStore:
    def __init__(self, ok: bool = True):
        self.ok = ok

    def ping(self) -> bool:
        return self.ok

    def stats(self) -> dict:
        return {"table": "chunks_fake_768", "chunks": 12, "docs": 3}


def fake_response(query: str = "ติดตั้ง ollama") -> SearchResponse:
    h1 = Hit("a" * 40, "D:/notes/setup.md", "คู่มือ", "บทนำ › ติดตั้ง", 0, "ติดตั้ง Ollama ก่อน", 0.0)
    h2 = Hit("b" * 40, "D:/notes/<script>.md", "<b>x</b>", "", 1, "<img src=x onerror=alert(1)>", 0.0)
    return SearchResponse(
        query=query,
        query_tokens="ติดตั้ง ollama",
        results=[
            Result(h1, 0.0325, vector_rank=1, fulltext_rank=2, vector_sim=0.81234),
            Result(h2, 0.0161, vector_rank=None, fulltext_rank=1, vector_sim=None),
        ],
        timings_ms={"embed": 40, "vector": 5, "fulltext": 3},
    )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web, "get_store", lambda: FakeStore())
    monkeypatch.setattr(web, "_ollama_ok", lambda: True)
    monkeypatch.setattr("local_brain.cli.check_ollama", lambda cfg: {"ok": True, "models": ["embeddinggemma:latest"]})
    monkeypatch.setattr(web, "ingest_job", web.IngestJob())
    return TestClient(web.app, base_url="http://127.0.0.1")


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        name = re.search(r"^event: (.+)$", block, re.MULTILINE).group(1)
        data = re.search(r"^data: (.+)$", block, re.MULTILINE).group(1)
        events.append((name, json.loads(data)))
    return events


# ---------- page / status ----------
def test_index_is_offline_and_thai(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    body = r.text
    assert 'lang="th"' in body
    assert not re.search(r"https?://", body), "หน้าเว็บต้องไม่โหลดอะไรจากอินเทอร์เน็ต"
    assert not re.search(r"\bsrc\s*=\s*[\"']//", body), "ห้าม protocol-relative URL"
    # sink ที่แปลงสตริงเป็น HTML — ข้อความจากเอกสารต้องเข้า DOM ด้วย textContent เท่านั้น
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "DOMParser"):
        assert sink not in body, sink
    assert "letter-spacing" not in body


@pytest.mark.parametrize("path", ["/api/search?q=x", "/api/ask?q=x"])
def test_rejects_cross_site_fetch(client, monkeypatch, path):
    called = []
    monkeypatch.setattr(search_mod, "search", lambda *a, **kw: called.append(1) or fake_response())
    monkeypatch.setattr(answer, "ask", lambda *a, **kw: called.append(1) or iter(()))
    r = client.get(path, headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    assert called == [], "ต้องไม่ค้น/ไม่โหลด LLM เมื่อถูกเรียกจากเว็บอื่น"
    # same-origin / none / ไม่มี header (curl) ยังใช้ได้
    for hdr in ({"Sec-Fetch-Site": "same-origin"}, {"Sec-Fetch-Site": "none"}, {}):
        assert client.get(path, headers=hdr).status_code == 200


def test_ingest_rejects_cross_site(client):
    r = client.post("/api/ingest", headers={"X-Local-Brain": "1", "Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    assert client.get("/api/ingest").json()["running"] is False


def test_ask_model_allowlist(client, monkeypatch):
    seen = []

    def fake_ask(q, cfg=None, model=None):
        seen.append(model)
        yield AnswerEvent("done", stats={})

    monkeypatch.setattr(answer, "ask", fake_ask)
    r = client.get("/api/ask", params={"q": "x", "model": "llama3.1:70b"})
    assert r.status_code == 400
    assert "qwen3.5:2b" in r.json()["detail"]
    for ok in ("qwen3.5:2b", "qwen3.5:0.8b", "qwen3:1.7b", "iapp/chinda-qwen3-4b", web.settings().ollama.llm):
        assert client.get("/api/ask", params={"q": "x", "model": ok}).status_code == 200
    assert client.get("/api/ask", params={"q": "x"}).status_code == 200  # ไม่ระบุ = ใช้ค่าใน config
    assert seen[-1] is None and "llama3.1:70b" not in seen


def test_rejects_foreign_host_header(client):
    r = client.get("/api/stats", headers={"host": "evil.example"})
    assert r.status_code == 400


def test_health_ok_and_down(client, monkeypatch):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "seekdb": True, "ollama": True}
    monkeypatch.setattr(web, "_ollama_ok", lambda: False)
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json() == {"ok": False, "seekdb": True, "ollama": False}


def test_stats(client):
    r = client.get("/api/stats")
    assert r.status_code == 200
    s = r.json()
    assert (s["docs"], s["chunks"]) == (3, 12)
    assert s["seekdb"]["ok"] and s["ollama"]["ok"]
    assert {"table", "embed_model", "llm", "sources"} <= s.keys()


# ---------- search ----------
def test_search_json_shape(client, monkeypatch):
    seen = {}

    def fake_search(q, mode="hybrid", k=None, cfg=None, store=None):
        seen.update(q=q, mode=mode, k=k)
        return fake_response(q)

    monkeypatch.setattr(search_mod, "search", fake_search)
    r = client.get("/api/search", params={"q": "ติดตั้ง ollama", "mode": "fulltext", "k": 3})
    assert r.status_code == 200
    assert seen == {"q": "ติดตั้ง ollama", "mode": "fulltext", "k": 3}
    data = r.json()
    assert data["query_tokens"] == "ติดตั้ง ollama"
    assert set(data["timings"]) == {"embed", "vector", "fulltext", "total"}
    first = data["results"][0]
    assert set(first) == {
        "n", "id", "title", "section", "doc_path", "text", "score",
        "vector_rank", "fulltext_rank", "vector_sim",
    }
    assert first["n"] == 1 and first["vector_rank"] == 1 and first["vector_sim"] == 0.8123
    assert data["results"][1]["vector_rank"] is None
    # ข้อความเอกสารส่งดิบเป็น JSON — การ escape ทำฝั่งหน้าเว็บด้วย textContent
    assert data["results"][1]["text"] == "<img src=x onerror=alert(1)>"


@pytest.mark.parametrize("params", [{"q": ""}, {"q": "x", "mode": "sql"}, {"q": "x", "k": 0}, {"q": "x", "k": 51}])
def test_search_validation(client, params):
    assert client.get("/api/search", params=params).status_code == 422


def test_search_seekdb_down_is_503_thai(client, monkeypatch):
    def boom(*a, **kw):
        raise SeekDBUnavailable("connection refused")

    monkeypatch.setattr(search_mod, "search", boom)
    r = client.get("/api/search", params={"q": "x"})
    assert r.status_code == 503
    assert "docker compose up -d" in r.json()["detail"]


# ---------- ask (SSE) ----------
def test_ask_sse_event_order(client, monkeypatch):
    def fake_ask(q, cfg=None, model=None):
        assert model == "qwen3:1.7b"
        yield AnswerEvent("sources", sources=[{"n": 1, "id": "a", "doc_path": "D:/x.md", "title": "t",
                                                "section": "", "text": "ข้อความ", "score": 0.03}])
        yield AnswerEvent("text", text="ติดตั้ง Ollama ก่อน ")
        yield AnswerEvent("text", text="[1]")
        yield AnswerEvent("done", stats={"output_tok_s": 12.5, "search_ms": {"embed": 40}})

    monkeypatch.setattr(answer, "ask", fake_ask)
    r = client.get("/api/ask", params={"q": "ติดตั้งยังไง", "model": "qwen3:1.7b"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["sources", "text", "text", "done"]
    assert events[0][1]["sources"][0]["doc_path"] == "D:/x.md"
    assert "".join(d["text"] for e, d in events if e == "text") == "ติดตั้ง Ollama ก่อน [1]"
    assert events[-1][1]["stats"]["output_tok_s"] == 12.5


def test_ask_error_becomes_event(client, monkeypatch):
    def fake_ask(q, cfg=None, model=None):
        yield AnswerEvent("sources", sources=[])
        raise OllamaError("model 'nope' not found")

    monkeypatch.setattr(answer, "ask", fake_ask)
    events = parse_sse(client.get("/api/ask", params={"q": "x"}).text)
    assert [e for e, _ in events] == ["sources", "error"]
    assert "ollama pull" in events[1][1]["message"]


# ---------- ingest ----------
def test_ingest_background_and_409(client, monkeypatch):
    release = threading.Event()

    def fake_run(cfg=None, full=False, on_progress=None):
        assert full is False
        on_progress("สแกน 2 ไฟล์")
        release.wait(5)
        on_progress("เสร็จ")
        return types.SimpleNamespace(
            scanned=2, added=1, updated=0, unchanged=1, deleted=0, failed=0,
            chunks_written=4, errors=[("D:/bad.pdf", "อ่านไม่ได้")], seconds=0.5,
        )

    monkeypatch.setitem(sys.modules, "local_brain.ingest", types.SimpleNamespace(run=fake_run))

    assert client.post("/api/ingest").status_code == 403  # ไม่มี header กัน CSRF
    hdr = {"X-Local-Brain": "1"}
    r1 = client.post("/api/ingest", headers=hdr)
    assert r1.status_code == 202 and r1.json()["running"] is True
    r2 = client.post("/api/ingest", headers=hdr)
    assert r2.status_code == 409
    release.set()

    deadline = time.time() + 5
    status = client.get("/api/ingest").json()
    while status["running"] and time.time() < deadline:
        time.sleep(0.05)
        status = client.get("/api/ingest").json()
    assert status["running"] is False
    assert status["error"] is None
    assert status["report"]["added"] == 1
    assert status["report"]["errors"] == [["D:/bad.pdf", "อ่านไม่ได้"]]
    assert status["progress"] == ["สแกน 2 ไฟล์", "เสร็จ"]
    # รอบใหม่เริ่มได้หลังรอบก่อนจบ
    assert client.post("/api/ingest", headers=hdr).status_code == 202
