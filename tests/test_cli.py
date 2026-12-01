"""CLI — แยกวิเคราะห์อาร์กิวเมนต์ + คำสั่งที่ monkeypatch dependency แล้ว"""

from __future__ import annotations

import sys
import types

import pytest

from local_brain import answer, cli
from local_brain import search as search_mod
from local_brain.answer import AnswerEvent
from local_brain.search import Result, SearchResponse
from local_brain.store import Hit, SeekDBUnavailable


def test_parser_search_options():
    a = cli.build_parser().parse_args(["search", "ติดตั้ง", "--mode", "fulltext", "-k", "3"])
    assert (a.command, a.query, a.mode, a.k) == ("search", "ติดตั้ง", "fulltext", 3)
    a = cli.build_parser().parse_args(["serve"])
    assert (a.host, a.port) == ("127.0.0.1", 8765)
    a = cli.build_parser().parse_args(["ingest", "--full"])
    assert a.full is True
    a = cli.build_parser().parse_args(["ask", "q", "--model", "qwen3:1.7b"])
    assert a.model == "qwen3:1.7b"


@pytest.mark.parametrize("argv", [[], ["search"], ["search", "x", "--mode", "sql"], ["nope"]])
def test_parser_rejects_bad_args(argv):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(argv)


def test_search_command_output(monkeypatch, capsys):
    long_text = "บทนำยาว ๆ " * 40 + "ติดตั้ง Ollama ด้วย winget แล้วเปิดโปรแกรม " + "ท้าย " * 40
    hit = Hit("a" * 40, "D:/notes/setup.md", "คู่มือ", "บทนำ › ติดตั้ง", 0, long_text, 0.0)

    def fake_search(q, mode="hybrid", k=None, cfg=None, store=None):
        assert (q, mode, k) == ("ติดตั้ง ollama", "hybrid", 2)
        return SearchResponse(
            q, "ติดตั้ง ollama", [Result(hit, 0.0325, 1, 2, 0.81)], {"embed": 40, "vector": 5, "fulltext": 3}
        )

    monkeypatch.setattr(search_mod, "search", fake_search)
    assert cli.main(["search", "ติดตั้ง ollama", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "[1] คู่มือ › บทนำ › ติดตั้ง" in out
    assert "D:/notes/setup.md" in out
    assert "vec#1" in out and "ft#2" in out
    assert "ติดตั้ง Ollama" in out  # snippet ตัดรอบคำค้น ไม่ใช่ต้นข้อความ
    assert "embed 40 ms" in out


def test_ask_command_prints_sources_then_answer_then_stats(monkeypatch, capsys):
    def fake_ask(q, cfg=None, model=None):
        yield AnswerEvent("sources", sources=[{"n": 1, "id": "a", "doc_path": "D:/x.md", "title": "t",
                                                "section": "s", "text": "", "score": 0.03}])
        yield AnswerEvent("text", text="คำตอบ [1]")
        yield AnswerEvent("done", stats={"prompt_tokens": 100, "prompt_tok_s": 80.0, "output_tokens": 20,
                                         "output_tok_s": 12.5, "load_s": 1.2, "total_s": 4.0})

    monkeypatch.setattr(answer, "ask", fake_ask)
    assert cli.main(["ask", "อะไร"]) == 0
    out = capsys.readouterr().out
    assert out.index("[1] t › s") < out.index("คำตอบ [1]") < out.index("12.5 tok/s")
    assert "โหลดโมเดล 1.2 s" in out and "รวม 4.0 s" in out


def test_service_down_gives_thai_message(monkeypatch, capsys):
    def boom(*a, **kw):
        raise SeekDBUnavailable("refused")

    monkeypatch.setattr(search_mod, "search", boom)
    assert cli.main(["search", "x"]) == 2
    assert "docker compose up -d" in capsys.readouterr().err


def test_ingest_command(monkeypatch, capsys):
    def fake_run(cfg=None, full=False, on_progress=None):
        on_progress("อ่าน a.md")
        return types.SimpleNamespace(scanned=1, added=1, updated=0, unchanged=0, deleted=0, failed=0,
                                     chunks_written=3, errors=[], seconds=0.2)

    monkeypatch.setitem(sys.modules, "local_brain.ingest", types.SimpleNamespace(run=fake_run))
    assert cli.main(["ingest"]) == 0
    out = capsys.readouterr().out
    assert "อ่าน a.md" in out and "เพิ่ม 1" in out and "เขียน 3 chunk" in out


def test_make_snippet_centres_on_token():
    text = "ก" * 500 + " seekdb " + "ข" * 500
    s = cli.make_snippet(text, "seekdb", width=100)
    assert "seekdb" in s and s.startswith("… ") and s.endswith(" …")
