"""MCP server (stdio) ให้ Claude Code ค้นคลังความรู้ส่วนตัวในเครื่องได้

รัน: `uv run --directory D:/Project/local-brain python -m local_brain.mcp_server`
stdout เป็นของโปรโตคอล MCP เท่านั้น — log ทุกอย่างไป stderr

หมายเหตุ: mcp 2.x เปลี่ยนชื่อ FastMCP เป็น MCPServer (from mcp.server.mcpserver import MCPServer)
"""

from __future__ import annotations

import importlib
import logging
import sys
import threading

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from local_brain import answer
from local_brain import search as search_mod
from local_brain.cli import friendly_error, gather_stats, is_service_error, report_dict

log = logging.getLogger("local_brain.mcp")

INSTRUCTIONS = """\
local-brain = the user's local personal knowledge base (Thai and English notes, docs, PDFs) indexed
on this machine. Use search_brain first when the user asks about their own notes, projects, or
"what did I write about X"; it is fast and returns source passages with file paths. Use ask_brain
only when a short synthesized Thai answer is wanted (a small local LLM, slower). Cite file paths.
คลังความรู้ส่วนตัวของผู้ใช้ในเครื่องนี้ (โน้ต/เอกสารภาษาไทยและอังกฤษ) — ค้นด้วย search_brain ก่อนเสมอ"""

mcp = MCPServer(name="local-brain", instructions=INSTRUCTIONS)
_ingest_lock = threading.Lock()


def _tool_error(exc: Exception) -> ToolError:
    log.warning("tool failed: %s", exc)
    return ToolError(friendly_error(exc))


@mcp.tool()
def search_brain(query: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
    """Search the user's local personal knowledge base (Thai/English notes and documents).

    ค้นคลังความรู้ส่วนตัวของผู้ใช้ในเครื่อง (โน้ต เอกสาร ภาษาไทย/อังกฤษ) — เร็ว ไม่ใช้ LLM

    Use this whenever the user asks about their own notes, projects, wiki, or past writing.
    Returns the best-matching passages with title, section, file path and relevance score.

    Args:
        query: search text in Thai or English / คำค้นภาษาไทยหรืออังกฤษ
        k: number of passages to return (1-20) / จำนวนผลลัพธ์
        mode: "hybrid" (default, best), "vector" (meaning only), or "fulltext" (exact words; works
            even when Ollama is down) / วิธีค้น
    """
    if mode not in ("hybrid", "vector", "fulltext"):
        raise ToolError('mode ต้องเป็น "hybrid", "vector" หรือ "fulltext"')
    k = max(1, min(int(k), 20))
    try:
        resp = search_mod.search(query, mode=mode, k=k)
    except Exception as exc:
        if is_service_error(exc):
            raise _tool_error(exc) from exc
        raise
    return [
        {
            "n": n,
            "title": r.hit.title,
            "section": r.hit.section,
            "path": r.hit.doc_path,
            "text": r.hit.text,
            "score": round(r.score, 4),
        }
        for n, r in enumerate(resp.results, start=1)
    ]


@mcp.tool()
def ask_brain(question: str) -> dict:
    """Ask a question answered by a small local LLM from the user's personal knowledge base.

    ถามคำถามแล้วให้ LLM เล็กในเครื่องสรุปคำตอบภาษาไทยจากคลังความรู้ส่วนตัว พร้อมเลขอ้างอิง [n]

    Slower than search_brain (loads a local model, several seconds to a minute on CPU).
    Prefer search_brain and read the passages yourself unless a quick local summary is wanted.
    Returns {"answer": str, "sources": [{n, title, section, path, text, score}], "stats": {...}};
    citation [n] in the answer refers to sources[n-1].
    """
    text: list[str] = []
    sources: list[dict] = []
    stats: dict = {}
    try:
        for ev in answer.ask(question):
            if ev.kind == "sources":
                sources = [
                    {
                        "n": s["n"],
                        "title": s["title"],
                        "section": s["section"],
                        "path": s["doc_path"],
                        "text": s["text"],
                        "score": s["score"],
                    }
                    for s in ev.sources
                ]
            elif ev.kind == "text":
                text.append(ev.text)
            elif ev.kind == "done":
                stats = ev.stats
    except Exception as exc:
        if is_service_error(exc):
            raise _tool_error(exc) from exc
        raise
    return {"answer": "".join(text).strip(), "sources": sources, "stats": stats}


@mcp.tool()
def brain_stats() -> dict:
    """Show the status of the local knowledge base: document/chunk counts, models, service health.

    สถานะคลังความรู้: จำนวนเอกสาร/ชิ้น โมเดลที่ใช้ และ seekdb/Ollama ทำงานอยู่หรือไม่
    """
    return gather_stats()


@mcp.tool()
def update_brain() -> dict:
    """Re-index changed files in the user's knowledge base folders (incremental ingest).

    อัปเดตคลังความรู้: อ่านเฉพาะไฟล์ที่เพิ่ม/แก้/ลบตั้งแต่ครั้งก่อน แล้วเขียนดัชนีใหม่

    Call only when the user asks to refresh/update their knowledge base or says new notes are
    missing from search. Returns counts (scanned, added, updated, unchanged, deleted, failed,
    chunks_written, errors, seconds).
    """
    if not _ingest_lock.acquire(blocking=False):
        raise ToolError("กำลังอัปเดตคลังข้อมูลอยู่แล้ว รอให้เสร็จก่อน")
    try:
        ingest = importlib.import_module("local_brain.ingest")
        report = ingest.run(full=False, on_progress=lambda line: log.info("ingest: %s", line))
        return report_dict(report)
    except Exception as exc:
        if is_service_error(exc):
            raise _tool_error(exc) from exc
        raise
    finally:
        _ingest_lock.release()


def main() -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # ไม่ต้อง log ทุก request ไป Ollama
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
