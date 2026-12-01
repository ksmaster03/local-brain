"""MCP tools — เรียกตรงและผ่าน MCPServer.call_tool โดย monkeypatch dependency"""

from __future__ import annotations

import sys
import types

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from local_brain import answer, mcp_server
from local_brain import search as search_mod
from local_brain.answer import AnswerEvent
from local_brain.ollama import OllamaError
from local_brain.search import Result, SearchResponse
from local_brain.store import Hit


def fake_search(q, mode="hybrid", k=None, cfg=None, store=None):
    hits = [Hit(f"{i:040d}", f"D:/n/{i}.md", f"เอกสาร {i}", "หัวข้อ", 0, f"เนื้อหา {q}", 0.0) for i in range(k)]
    return SearchResponse(q, q, [Result(h, 0.03 - i * 0.001, i + 1, None, 0.8) for i, h in enumerate(hits)], {})


def test_tools_registered():
    names = {t.name for t in anyio.run(mcp_server.mcp.list_tools)}
    assert names == {"search_brain", "ask_brain", "brain_stats", "update_brain"}


def test_search_brain_direct(monkeypatch):
    monkeypatch.setattr(search_mod, "search", fake_search)
    out = mcp_server.search_brain("ติดตั้ง", k=2)
    assert [r["n"] for r in out] == [1, 2]
    assert set(out[0]) == {"n", "title", "section", "path", "text", "score"}
    assert out[0]["path"] == "D:/n/0.md"
    with pytest.raises(ToolError):
        mcp_server.search_brain("x", mode="sql")


def test_search_brain_via_protocol(monkeypatch):
    monkeypatch.setattr(search_mod, "search", fake_search)
    res = anyio.run(mcp_server.mcp.call_tool, "search_brain", {"query": "seekdb", "k": 3})
    dumped = res.model_dump()
    assert not dumped.get("is_error", dumped.get("isError"))
    assert "D:/n/2.md" in str(dumped)


def test_search_brain_service_down(monkeypatch):
    def boom(*a, **kw):
        raise OllamaError("model 'x' not found")

    monkeypatch.setattr(search_mod, "search", boom)
    with pytest.raises(ToolError, match="ollama pull"):
        mcp_server.search_brain("x")


def test_ask_brain_collects_stream(monkeypatch):
    def fake_ask(q, cfg=None, model=None):
        yield AnswerEvent("sources", sources=[{"n": 1, "id": "a", "doc_path": "D:/x.md", "title": "t",
                                                "section": "", "text": "ข้อความ", "score": 0.03}])
        yield AnswerEvent("text", text="ตอบ ")
        yield AnswerEvent("text", text="[1]")
        yield AnswerEvent("done", stats={"total_s": 3.1})

    monkeypatch.setattr(answer, "ask", fake_ask)
    out = mcp_server.ask_brain("อะไร")
    assert out["answer"] == "ตอบ [1]"
    assert out["sources"][0]["path"] == "D:/x.md"
    assert out["stats"] == {"total_s": 3.1}


def test_brain_stats(monkeypatch):
    class FakeStore:
        def __init__(self, cfg=None):
            pass

        def ping(self):
            return False

    monkeypatch.setattr("local_brain.store.Store", FakeStore)
    monkeypatch.setattr("local_brain.cli.check_ollama", lambda cfg: {"ok": False, "models": [], "error": "down"})
    s = mcp_server.brain_stats()
    assert s["seekdb"]["ok"] is False and s["ollama"]["ok"] is False and s["docs"] is None


def test_update_brain(monkeypatch):
    def fake_run(cfg=None, full=False, on_progress=None):
        assert full is False
        on_progress("x")
        return types.SimpleNamespace(scanned=3, added=0, updated=1, unchanged=2, deleted=0, failed=0,
                                     chunks_written=2, errors=[], seconds=0.1)

    monkeypatch.setitem(sys.modules, "local_brain.ingest", types.SimpleNamespace(run=fake_run))
    rep = mcp_server.update_brain()
    assert rep["updated"] == 1 and rep["errors"] == []
