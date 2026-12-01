"""unit test ของ ingest ที่ไม่แตะ seekdb/Ollama — Store และ embedding ถูกแทนด้วยของปลอม"""

import os
from pathlib import Path
from typing import ClassVar

import pytest

from local_brain import ingest
from local_brain.config import PROJECT_ROOT, load
from local_brain.store import DocRecord


def _cfg(*sources, **ingest_overrides):
    return load(
        seekdb={"database": "local_brain_test"},
        ingest={"sources": [str(s) for s in sources], **ingest_overrides},
    )


# ---------- doc_path / _under ----------
def test_doc_path_forward_slash_absolute_upper_drive():
    p = ingest.doc_path(r"c:\Some\Dir\..\note.md")
    assert p == "C:/Some/note.md"
    rel = ingest.doc_path("x/y.md")
    assert os.path.isabs(rel) and "\\" not in rel and rel.endswith("/x/y.md")


def test_under():
    roots = ["D:/Vault", "E:/single.md"]
    assert ingest._under("D:/Vault/a.md", roots)
    assert ingest._under("d:/vault/sub/a.md", roots)  # Windows ไม่สนตัวพิมพ์
    assert ingest._under("E:/single.md", roots)
    assert not ingest._under("D:/Vault2/a.md", roots)  # prefix ชื่อคล้าย ≠ อยู่ใต้
    assert not ingest._under("D:/Other/a.md", roots)
    assert not ingest._under("D:/Vault/a.md", [])


def test_relative_source_resolves_against_project_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # cwd อื่น ต้องไม่มีผล
    assert ingest.resolve_source("examples/sample-notes") == Path(
        os.path.abspath(PROJECT_ROOT / "examples" / "sample-notes")
    )
    assert ingest.resolve_source(tmp_path / "abs") == tmp_path / "abs"


# ---------- scan ----------
def _make_tree(root: Path) -> None:
    (root / "sub").mkdir(parents=True)
    (root / "a.md").write_text("a", encoding="utf-8")
    (root / "B.TXT").write_text("b", encoding="utf-8")
    (root / "sub" / "c.docx").write_bytes(b"x")
    (root / "sub" / "~$c.docx").write_bytes(b"lock")  # ไฟล์ล็อกของ Word
    (root / "sub" / ".hidden.md").write_text("h", encoding="utf-8")
    (root / "data.csv").write_text("x", encoding="utf-8")
    for d in (".obsidian", ".git", "node_modules", "Node_Modules2"):
        (root / d).mkdir()
        (root / d / "x.md").write_text("x", encoding="utf-8")


def test_scan_filters(tmp_path):
    _make_tree(tmp_path)
    res = ingest.scan(_cfg(tmp_path))
    names = sorted(p.relative_to(tmp_path).as_posix() for p in res.files)
    assert names == ["B.TXT", "Node_Modules2/x.md", "a.md", "sub/c.docx"]
    assert res.roots == [ingest.doc_path(tmp_path)]
    assert res.failed_dirs == [] and res.errors == []


def test_scan_extension_filter_without_dot(tmp_path):
    _make_tree(tmp_path)
    res = ingest.scan(_cfg(tmp_path, extensions=["md"]))
    assert sorted(p.name for p in res.files) == ["a.md", "x.md"]


def test_scan_missing_source(tmp_path):
    (tmp_path / "ok").mkdir()
    (tmp_path / "ok" / "a.md").write_text("a", encoding="utf-8")
    res = ingest.scan(_cfg(tmp_path / "ok", tmp_path / "gone"))
    assert len(res.files) == 1
    assert res.roots == [ingest.doc_path(tmp_path / "ok")]
    assert res.errors == [(str(tmp_path / "gone"), "source not found")]


def _fail_scandir(monkeypatch, bad: Path):
    real = os.scandir
    bad_key = ingest.doc_path(bad)

    def fake(path):
        if ingest.doc_path(path) == bad_key:
            raise PermissionError(13, "Access is denied", str(path))
        return real(path)

    monkeypatch.setattr(ingest.os, "scandir", fake)


def test_scan_records_failed_dir(tmp_path, monkeypatch):
    _make_tree(tmp_path)
    _fail_scandir(monkeypatch, tmp_path / "sub")
    res = ingest.scan(_cfg(tmp_path))
    assert res.failed_dirs == [ingest.doc_path(tmp_path / "sub")]
    assert res.errors[0][0] == ingest.doc_path(tmp_path / "sub")
    assert res.errors[0][1].startswith("scandir:")
    assert not any(p.parent.name == "sub" for p in res.files)


# ---------- run() กับ Store ปลอม ----------
class FakeStore:
    docs: ClassVar[dict[str, DocRecord]] = {}

    def __init__(self, cfg=None):
        self.table = "fake_table"
        self.deleted: list[str] = []

    def list_docs(self):
        return dict(FakeStore.docs)

    def replace_doc(self, path, doc_hash, mtime, chunks):
        FakeStore.docs[path] = DocRecord(path, doc_hash, mtime, len(chunks))
        return len(chunks)

    def delete_doc(self, path):
        FakeStore.docs.pop(path, None)


@pytest.fixture
def fake(monkeypatch):
    FakeStore.docs = {}
    monkeypatch.setattr(ingest, "Store", FakeStore)
    calls: list[str] = []

    def fake_embed(texts, titles, cfg=None):
        calls.extend(texts)
        return [[0.0] * 4 for _ in texts]

    monkeypatch.setattr(ingest.ollama, "embed_documents", fake_embed)
    return calls


def _write_notes(root: Path, names: list[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for n in names:
        (root / n).write_text(f"# {n}\n\nเนื้อหาของ {n}", encoding="utf-8")


def test_run_incremental_counts_and_mtime_skip(tmp_path, fake, monkeypatch):
    _write_notes(tmp_path, ["a.md", "b.md"])
    cfg = _cfg(tmp_path)
    r1 = ingest.run(cfg)
    assert (r1.added, r1.unchanged, r1.failed) == (2, 0, 0)
    n_embedded = len(fake)

    # mtime เท่าเดิม → ไม่อ่านไฟล์เลย
    real_read = Path.read_bytes

    def no_read(self):
        raise AssertionError(f"read_bytes called for unchanged file {self}")

    monkeypatch.setattr(Path, "read_bytes", no_read)
    r2 = ingest.run(cfg)
    assert (r2.added, r2.updated, r2.unchanged) == (0, 0, 2)
    monkeypatch.setattr(Path, "read_bytes", real_read)

    # touch โดยเนื้อหาเดิม → hash ตัดสินว่า unchanged ไม่ embed ใหม่
    a = tmp_path / "a.md"
    st = a.stat()
    os.utime(a, (st.st_atime, st.st_mtime + 10))
    r3 = ingest.run(cfg)
    assert (r3.updated, r3.unchanged) == (0, 2)
    assert len(fake) == n_embedded

    # เนื้อหาเปลี่ยน → updated
    a.write_text("# a\n\nเนื้อหาใหม่", encoding="utf-8")
    os.utime(a, (st.st_atime, st.st_mtime + 20))
    r4 = ingest.run(cfg)
    assert (r4.updated, r4.unchanged) == (1, 1)

    # full=True ไม่สน mtime/hash
    r5 = ingest.run(cfg, full=True)
    assert (r5.updated, r5.unchanged) == (2, 0)


def test_run_scandir_failure_never_deletes(tmp_path, fake, monkeypatch):
    _write_notes(tmp_path, ["top.md"])
    _write_notes(tmp_path / "sub", ["s1.md", "s2.md"])
    cfg = _cfg(tmp_path)
    assert ingest.run(cfg).added == 3

    _fail_scandir(monkeypatch, tmp_path / "sub")
    r = ingest.run(cfg)
    assert r.deleted == 0
    assert ingest.doc_path(tmp_path / "sub" / "s1.md") in FakeStore.docs
    assert any(msg.startswith("scandir:") for _, msg in r.errors)


def test_run_missing_source_never_deletes(tmp_path, fake):
    vault = tmp_path / "vault"
    _write_notes(vault, ["a.md"])
    assert ingest.run(_cfg(vault)).added == 1
    vault.joinpath("a.md").unlink()
    vault.rmdir()
    r = ingest.run(_cfg(vault))
    assert r.deleted == 0 and len(FakeStore.docs) == 1


def test_run_mass_delete_guard(tmp_path, fake):
    names = [f"n{i}.md" for i in range(10)]
    _write_notes(tmp_path, names)
    cfg = _cfg(tmp_path)
    assert ingest.run(cfg).added == 10

    for n in names[:7]:  # หาย 7/10 (>50% และ >5) → ระงับ
        (tmp_path / n).unlink()
    r = ingest.run(cfg)
    assert r.deleted == 0
    assert len(FakeStore.docs) == 10
    assert any("skip delete" in msg and "allow_mass_delete" in msg for _, msg in r.errors)

    r = ingest.run(cfg, allow_mass_delete=True)
    assert r.deleted == 7 and len(FakeStore.docs) == 3


def test_run_small_delete_not_guarded(tmp_path, fake):
    names = [f"n{i}.md" for i in range(4)]
    _write_notes(tmp_path, names)
    cfg = _cfg(tmp_path)
    ingest.run(cfg)
    for n in names[:3]:  # 3/4 = 75% แต่ไม่เกิน 5 → ลบได้
        (tmp_path / n).unlink()
    r = ingest.run(cfg)
    assert r.deleted == 3 and r.errors == []
