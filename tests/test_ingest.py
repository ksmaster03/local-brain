"""integration: seekdb (database local_brain_test เท่านั้น) + Ollama embeddinggemma จริง

ข้ามอัตโนมัติถ้า seekdb หรือ Ollama ต่อไม่ได้ · ลบเอกสารที่เทสต์สร้างทิ้งตอนจบ
(ไม่ DROP DATABASE เพราะ agent/เทสต์อื่นอาจใช้ local_brain_test พร้อมกัน)
"""

import time

import httpx
import pytest

from local_brain import ingest, thai
from local_brain.config import load
from local_brain.store import Store

pytestmark = pytest.mark.integration

TEST_DB = "local_brain_test"


def _ollama_ok(cfg) -> bool:
    try:
        r = httpx.get(f"{cfg.ollama.url}/api/tags", timeout=3)
        names = {m.get("name", "").split(":")[0] for m in r.json().get("models", [])}
        return r.status_code == 200 and cfg.ollama.embed.split(":")[0] in names
    except (httpx.HTTPError, ValueError):
        return False


@pytest.fixture
def env(tmp_path):
    src = tmp_path / "vault"
    src.mkdir()
    cfg = load(
        seekdb={"database": TEST_DB},
        ollama={"embed": "embeddinggemma", "embed_dim": 768},
        ingest={"sources": [src.as_posix()]},
    )
    assert cfg.seekdb.database == TEST_DB
    store = Store(cfg)
    if not store.ping():
        pytest.skip("seekdb ต่อไม่ได้")
    if not _ollama_ok(cfg):
        pytest.skip("Ollama ต่อไม่ได้ หรือไม่มีโมเดล embeddinggemma")
    yield cfg, store, src
    # เก็บกวาด: ลบทุกเอกสารใต้โฟลเดอร์ชั่วคราวนี้
    root = ingest.doc_path(src)
    for path in store.list_docs():
        if path.startswith(root + "/"):
            store.delete_doc(path)


def test_incremental_ingest_roundtrip(env):
    import docx

    cfg, store, src = env
    (src / "durian.md").write_text(
        "---\ntitle: ผลไม้ไทย\n---\n# ผลไม้ไทย\n\n## ทุเรียน\n\n"
        "ทุเรียนเป็นราชาแห่งผลไม้ มีกลิ่นแรงและรสหวานมัน ปลูกมากในจังหวัดจันทบุรี\n\n"
        "## มังคุด\n\nมังคุดได้ชื่อว่าราชินีแห่งผลไม้ เนื้อขาว รสเปรี้ยวอมหวาน\n",
        encoding="utf-8",
    )
    sub = src / "notes"
    sub.mkdir()
    (sub / "english.txt").write_text(
        "Hybrid search combines BM25 full-text ranking with dense vector similarity "
        "using reciprocal rank fusion.",
        encoding="utf-8",
    )
    d = docx.Document()
    d.add_heading("Meeting", level=1)
    d.add_paragraph("ประชุมทีมเรื่องการติดตั้งเซิร์ฟเวอร์ใหม่ วันจันทร์หน้า")
    d.add_paragraph("Action items: migrate the database and update DNS records.")
    d.save(sub / "meeting.docx")
    # ต้องถูกข้าม: โฟลเดอร์ซ่อน / exclude_dirs / นามสกุลอื่น
    (src / ".obsidian").mkdir()
    (src / ".obsidian" / "x.md").write_text("ignored", encoding="utf-8")
    (src / "node_modules").mkdir()
    (src / "node_modules" / "y.md").write_text("ignored", encoding="utf-8")
    (src / "data.csv").write_text("a,b", encoding="utf-8")

    msgs: list[str] = []
    t0 = time.perf_counter()
    r1 = ingest.run(cfg, on_progress=msgs.append)
    elapsed = time.perf_counter() - t0
    assert r1.errors == [], r1.errors
    assert (r1.scanned, r1.added, r1.updated, r1.unchanged, r1.deleted, r1.failed) == (3, 3, 0, 0, 0, 0)
    assert r1.chunks_written >= 4
    print(f"\n[run1] {r1.chunks_written} chunks in {elapsed:.2f}s · {msgs[-1]}")

    docs = store.list_docs()
    durian = ingest.doc_path(src / "durian.md")
    assert durian in docs and "/" in durian and "\\" not in durian

    # full-text ภาษาไทย (ตัดคำด้วย thai.py ทั้งสองฝั่ง)
    hits = store.search_fulltext(thai.tokenize_for_query("จันทบุรี"), 5)
    assert any(h.doc_path == durian for h in hits), hits
    hit = next(h for h in hits if h.doc_path == durian)
    assert hit.title == "ผลไม้ไทย"
    assert hit.section == "ทุเรียน"
    assert hit.text.startswith("ทุเรียน\n")

    # รอบ 2: ไม่มีอะไรเปลี่ยน
    r2 = ingest.run(cfg)
    assert (r2.scanned, r2.added, r2.updated, r2.unchanged, r2.deleted) == (3, 0, 0, 3, 0)
    assert r2.chunks_written == 0

    # แก้ไฟล์หนึ่ง → updated
    (sub / "english.txt").write_text("Changed content about reranking with cross encoders.", encoding="utf-8")
    r3 = ingest.run(cfg)
    assert (r3.added, r3.updated, r3.unchanged, r3.deleted) == (0, 1, 2, 0)

    # ลบไฟล์หนึ่ง → deleted (และ chunk หายจาก full-text)
    (src / "durian.md").unlink()
    r4 = ingest.run(cfg)
    assert (r4.scanned, r4.added, r4.updated, r4.unchanged, r4.deleted) == (2, 0, 0, 2, 1)
    assert durian not in store.list_docs()
    hits = store.search_fulltext(thai.tokenize_for_query("จันทบุรี"), 5)
    assert not any(h.doc_path == durian for h in hits)

    # full=True ทำใหม่ทั้งหมด
    r5 = ingest.run(cfg, full=True)
    assert (r5.updated, r5.unchanged) == (2, 0)


def test_failed_file_does_not_stop_run(env):
    cfg, _store, src = env
    (src / "good.md").write_text("# Good\n\nเอกสารปกติที่อ่านได้", encoding="utf-8")
    (src / "broken.docx").write_bytes(b"not a zip file")
    r = ingest.run(cfg)
    assert r.added == 1 and r.failed == 1
    assert r.errors and r.errors[0][0].endswith("/broken.docx")
