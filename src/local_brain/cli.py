"""คำสั่ง `local-brain ingest|search|ask|stats|serve|mcp`

โมดูลนี้ import แค่ของเบา (argparse) ที่ระดับโมดูล — ของหนัก (pythainlp, fastapi, mcp) import
ในแต่ละคำสั่ง · helper ที่ใช้ร่วมกับ web/app.py และ mcp_server.py อยู่ด้านบนของไฟล์นี้
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import textwrap
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from local_brain.config import Settings
    from local_brain.search import Result
    from local_brain.store import Store

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


# ---------------------------------------------------------------------------
# shared helpers (web + mcp ใช้ด้วย)
# ---------------------------------------------------------------------------
def friendly_error(exc: BaseException) -> str:
    """แปลง exception จาก seekdb/Ollama เป็นข้อความไทยที่บอกวิธีแก้"""
    import httpx
    import pymysql

    from local_brain.config import settings
    from local_brain.ollama import OllamaError
    from local_brain.store import SeekDBUnavailable

    if isinstance(exc, SeekDBUnavailable):
        return (
            "ติดต่อฐานข้อมูล seekdb ไม่ได้ — เปิด Docker Desktop แล้วรัน `docker compose up -d` "
            f"ในโฟลเดอร์ local-brain ({exc})"
        )
    if isinstance(exc, pymysql.err.OperationalError):
        return f"ฐานข้อมูล seekdb ตอบกลับผิดพลาด — ลองใหม่อีกครั้ง หรือตรวจว่า container ยังทำงานอยู่ ({exc})"
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        return (
            f"ติดต่อ Ollama ที่ {settings().ollama.url} ไม่ได้ — เปิดโปรแกรม Ollama ก่อน "
            "(หรือรัน `ollama serve`) · ระหว่างนี้ค้นแบบคำตรง (fulltext) ได้"
        )
    if isinstance(exc, httpx.TimeoutException):
        return "Ollama ตอบช้าเกินกำหนด — เครื่องอาจกำลังโหลดโมเดล ลองใหม่อีกครั้ง"
    if isinstance(exc, OllamaError):
        msg = str(exc)
        hint = " — ติดตั้งโมเดลด้วย `ollama pull <ชื่อโมเดล>`" if "not found" in msg.lower() else ""
        return f"Ollama แจ้งข้อผิดพลาด: {msg}{hint}"
    return f"เกิดข้อผิดพลาด: {type(exc).__name__}: {exc}"


def is_service_error(exc: BaseException) -> bool:
    """exception ที่เกิดจากบริการภายนอกล่ม (ไม่ใช่บั๊กในโค้ด)"""
    import httpx
    import pymysql

    from local_brain.ollama import OllamaError
    from local_brain.store import SeekDBUnavailable

    return isinstance(exc, (SeekDBUnavailable, OllamaError, httpx.HTTPError, pymysql.err.OperationalError))


def check_ollama(cfg: Settings) -> dict:
    """ping Ollama /api/tags → {"ok", "models"} (ไม่ throw)"""
    import httpx

    try:
        r = httpx.get(f"{cfg.ollama.url}/api/tags", timeout=3)
        if r.status_code != 200:
            return {"ok": False, "models": [], "error": f"HTTP {r.status_code}"}
        names = [m.get("name", "") for m in r.json().get("models", [])]
        return {"ok": True, "models": names}
    except (httpx.HTTPError, ValueError) as exc:
        return {"ok": False, "models": [], "error": str(exc)}


def _model_installed(name: str, installed: list[str]) -> bool:
    # Ollama ตั้ง tag ":latest" ให้ชื่อที่ไม่มี tag
    want = name if ":" in name else f"{name}:latest"
    return want in installed or name in installed


def gather_stats(cfg: Settings | None = None, store: Store | None = None) -> dict:
    """สถานะคลัง + บริการ สำหรับ `stats`, /api/stats, brain_stats (ไม่ throw ถ้าบริการล่ม)"""
    from local_brain.config import settings
    from local_brain.store import Store

    cfg = cfg or settings()
    store = store or Store(cfg)
    s, o = cfg.seekdb, cfg.ollama
    info: dict[str, Any] = {
        "table": cfg.table,
        "database": s.database,
        "docs": None,
        "chunks": None,
        "embed_model": o.embed,
        "embed_dim": o.embed_dim,
        "llm": o.llm,
        "sources": list(cfg.ingest.sources),
        "seekdb": {"url": f"{s.host}:{s.port}", "ok": False},
        "ollama": {"url": o.url, "ok": False},
    }
    if store.ping():
        info["seekdb"]["ok"] = True
        try:
            st = store.stats()
            info["docs"], info["chunks"] = st["docs"], st["chunks"]
        except Exception as exc:  # noqa: BLE001 — รายงานสถานะ ไม่ให้ล้ม
            info["seekdb"]["error"] = friendly_error(exc)
    ol = check_ollama(cfg)
    info["ollama"]["ok"] = ol["ok"]
    if ol["ok"]:
        info["ollama"]["embed_installed"] = _model_installed(o.embed, ol["models"])
        info["ollama"]["llm_installed"] = _model_installed(o.llm, ol["models"])
    elif ol.get("error"):
        info["ollama"]["error"] = ol["error"]
    return info


def result_dict(n: int, r: Result) -> dict:
    """search.Result → JSON (ใช้ทั้ง /api/search และ MCP)"""
    h = r.hit
    return {
        "n": n,
        "id": h.id,
        "title": h.title,
        "section": h.section,
        "doc_path": h.doc_path,
        "text": h.text,
        "score": round(r.score, 4),
        "vector_rank": r.vector_rank,
        "fulltext_rank": r.fulltext_rank,
        "vector_sim": None if r.vector_sim is None else round(r.vector_sim, 4),
    }


def report_dict(report: Any) -> dict:
    """IngestReport (dataclass) → dict ที่ส่งเป็น JSON ได้"""
    from dataclasses import asdict, is_dataclass

    d = asdict(report) if is_dataclass(report) else dict(vars(report))
    d["errors"] = [list(e) for e in d.get("errors", [])]
    return d


def report_summary(rep: dict) -> str:
    return (
        f"เสร็จใน {rep.get('seconds', 0):.1f} วินาที · สแกน {rep.get('scanned', 0)} · "
        f"เพิ่ม {rep.get('added', 0)} · แก้ไข {rep.get('updated', 0)} · "
        f"เหมือนเดิม {rep.get('unchanged', 0)} · ลบ {rep.get('deleted', 0)} · "
        f"ล้มเหลว {rep.get('failed', 0)} · เขียน {rep.get('chunks_written', 0)} chunk"
    )


def make_snippet(text: str, query_tokens: str, width: int = 260) -> str:
    """ตัดข้อความรอบคำค้นที่เจอเป็นคำแรก ให้เห็นบริบท"""
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= width:
        return flat
    low = flat.lower()
    hits = [low.find(t) for t in query_tokens.split() if len(t) >= 2]
    hits = [p for p in hits if p >= 0]
    start = max(0, min(hits) - width // 4) if hits else 0
    piece = flat[start : start + width]
    return ("… " if start else "") + piece + (" …" if start + width < len(flat) else "")


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError, OSError):
            pass


def _out(*parts: Any, end: str = "\n") -> None:
    print(*parts, end=end, flush=True)


def cmd_ingest(args: argparse.Namespace) -> int:
    import importlib

    ingest = importlib.import_module("local_brain.ingest")
    _out("เริ่มอัปเดตคลังข้อมูล" + (" (สร้างใหม่ทั้งหมด)" if args.full else " (เฉพาะไฟล์ที่เปลี่ยน)"))
    report = ingest.run(full=args.full, on_progress=lambda line: _out("  " + line))
    rep = report_dict(report)
    _out(report_summary(rep))
    errors = rep.get("errors") or []
    for path, err in errors[:20]:
        _out(f"  ! {path}: {err}")
    if len(errors) > 20:
        _out(f"  … และอีก {len(errors) - 20} ไฟล์")
    return 1 if rep.get("failed") else 0


def _fmt_timings(t: dict) -> str:
    names = {"embed": "embed", "vector": "vector", "fulltext": "fulltext"}
    parts = [f"{names.get(k, k)} {v} ms" for k, v in t.items()]
    return " · ".join(parts) if parts else "-"


def cmd_search(args: argparse.Namespace) -> int:
    from local_brain import search as search_mod

    resp = search_mod.search(args.query, mode=args.mode, k=args.k)
    if not resp.results:
        _out("ไม่พบผลลัพธ์")
    for n, r in enumerate(resp.results, start=1):
        h = r.hit
        head = h.title + (f" › {h.section}" if h.section and h.section != h.title else "")
        ranks = []
        if r.vector_rank is not None:
            ranks.append(f"vec#{r.vector_rank}")
        if r.fulltext_rank is not None:
            ranks.append(f"ft#{r.fulltext_rank}")
        sim = f" · sim {r.vector_sim:.3f}" if r.vector_sim is not None else ""
        _out(f"[{n}] {head}")
        _out(f"    {h.doc_path}")
        _out(f"    score {r.score:.4f} ({', '.join(ranks) or '-'}){sim}")
        lines = textwrap.wrap(make_snippet(h.text, resp.query_tokens), width=96)[:3]
        for line in lines:
            _out(f"    {line}")
        _out()
    _out(f"คำค้นหลังตัดคำ: {resp.query_tokens or '-'}")
    _out(f"เวลา: {_fmt_timings(resp.timings_ms)}")
    return 0


def _fmt_answer_stats(st: dict) -> str:
    parts = []
    if st.get("prompt_tokens") is not None:
        parts.append(f"prompt {st['prompt_tokens']} tok @ {st.get('prompt_tok_s') or '-'} tok/s")
    if st.get("output_tokens") is not None:
        parts.append(f"output {st['output_tokens']} tok @ {st.get('output_tok_s') or '-'} tok/s")
    if st.get("load_s") is not None:
        parts.append(f"โหลดโมเดล {st['load_s']} s")
    if st.get("total_s") is not None:
        parts.append(f"รวม {st['total_s']} s")
    if st.get("search_ms"):
        parts.append(f"ค้นหา {_fmt_timings(st['search_ms'])}")
    return " · ".join(parts)


def cmd_ask(args: argparse.Namespace) -> int:
    from local_brain import answer

    for ev in answer.ask(args.question, model=args.model):
        if ev.kind == "sources":
            _out("แหล่งอ้างอิง:")
            if not ev.sources:
                _out("  (ไม่พบเอกสารที่เกี่ยวข้อง)")
            for s in ev.sources:
                head = s["title"] + (f" › {s['section']}" if s["section"] and s["section"] != s["title"] else "")
                _out(f"  [{s['n']}] {head}")
                _out(f"      {s['doc_path']}")
            _out()
            _out("คำตอบ:")
        elif ev.kind == "text":
            _out(ev.text, end="")
        elif ev.kind == "done":
            _out()
            _out()
            _out("สถิติ: " + (_fmt_answer_stats(ev.stats) or "-"))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    info = gather_stats()

    def ok(flag: bool) -> str:
        return "ทำงาน" if flag else "ติดต่อไม่ได้"

    rows = [
        ("ตาราง", info["table"]),
        ("ฐานข้อมูล", info["database"]),
        ("เอกสาร", "-" if info["docs"] is None else f"{info['docs']:,}"),
        ("chunk", "-" if info["chunks"] is None else f"{info['chunks']:,}"),
        ("โมเดล embedding", f"{info['embed_model']} ({info['embed_dim']} มิติ)"),
        ("โมเดลสรุป (LLM)", info["llm"]),
        ("โฟลเดอร์ต้นทาง", ", ".join(info["sources"])),
        ("seekdb", f"{ok(info['seekdb']['ok'])} · {info['seekdb']['url']}"),
        ("Ollama", f"{ok(info['ollama']['ok'])} · {info['ollama']['url']}"),
    ]
    ol = info["ollama"]
    if ol["ok"]:
        missing = [
            m
            for m, flag in ((info["embed_model"], ol["embed_installed"]), (info["llm"], ol["llm_installed"]))
            if not flag
        ]
        if missing:
            rows.append(("โมเดลที่ยังไม่ได้ติดตั้ง", ", ".join(missing)))
    width = max(len(k) for k, _ in rows)
    for k, v in rows:
        _out(f"{k.ljust(width)}  {v}")
    if not info["seekdb"]["ok"]:
        _out()
        _out("seekdb ไม่ทำงาน — เปิด Docker Desktop แล้วรัน `docker compose up -d` ในโฟลเดอร์ local-brain")
    if not ol["ok"]:
        _out("Ollama ไม่ทำงาน — เปิดโปรแกรม Ollama ก่อน (หรือรัน `ollama serve`)")
    return 0 if info["seekdb"]["ok"] and ol["ok"] else 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    host = args.host
    if host in LOOPBACK_HOSTS:
        allowed = "127.0.0.1,localhost,[::1]"
    elif host in ("0.0.0.0", "::"):
        allowed = "*"
    else:
        allowed = f"127.0.0.1,localhost,[::1],{host}"
    if host not in LOOPBACK_HOSTS:
        print(
            f"คำเตือน: เปิดให้เครื่องอื่นเข้าถึงที่ {host} — ทุกคนในเครือข่ายจะค้นเอกสารส่วนตัวของคุณได้",
            file=sys.stderr,
            flush=True,
        )
    os.environ["LOCAL_BRAIN_ALLOWED_HOSTS"] = allowed
    shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    _out(f"local-brain web: http://{shown}:{args.port}/  (Ctrl+C เพื่อหยุด)")
    uvicorn.run("local_brain.web.app:app", host=host, port=args.port, log_level="warning")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from local_brain import mcp_server

    mcp_server.main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="local-brain", description="ค้นคลังเอกสารส่วนตัวแบบ local (seekdb + Ollama)")
    sub = p.add_subparsers(dest="command", required=True, metavar="คำสั่ง")

    sp = sub.add_parser("ingest", help="อัปเดตคลังจากโฟลเดอร์ต้นทาง")
    sp.add_argument("--full", action="store_true", help="สร้างดัชนีใหม่ทั้งหมด (ไม่ใช่เฉพาะไฟล์ที่เปลี่ยน)")
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("search", help="ค้นหา (ไม่ใช้ LLM)")
    sp.add_argument("query")
    sp.add_argument("--mode", choices=["hybrid", "vector", "fulltext"], default="hybrid")
    sp.add_argument("-k", type=int, default=5, help="จำนวนผลลัพธ์ (default 5)")
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("ask", help="ถามแล้วให้ LLM สรุปจากเอกสาร")
    sp.add_argument("question")
    sp.add_argument("--model", default=None, help="ชื่อโมเดล Ollama (default ตาม config)")
    sp.set_defaults(func=cmd_ask)

    sp = sub.add_parser("stats", help="สถานะคลังและบริการ")
    sp.set_defaults(func=cmd_stats)

    sp = sub.add_parser("serve", help="เปิดหน้าเว็บ")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8765)
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("mcp", help="รัน MCP server (stdio) ให้ Claude Code เรียกใช้")
    sp.set_defaults(func=cmd_mcp)
    return p


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    args = build_parser().parse_args(argv)
    if args.command == "search" and not 1 <= args.k <= 100:
        print("-k ต้องอยู่ระหว่าง 1 ถึง 100", file=sys.stderr)
        return 2
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\nยกเลิกแล้ว", file=sys.stderr)
        return 130
    except Exception as exc:
        if not is_service_error(exc):
            raise
        print(friendly_error(exc), file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
