"""นำเข้าเอกสารจาก cfg.ingest.sources → seekdb แบบ incremental (เทียบ sha256 ของไฟล์)

ลำดับต่อไฟล์: load → chunk → tokenize (ไทย) → embed (Ollama) → Store.replace_doc
ไฟล์ใดพังให้บันทึกใน errors แล้วไปต่อ · แต่ถ้า seekdb/Ollama ต่อไม่ได้เลย ให้หยุดทั้งรอบ (raise)
"""

from __future__ import annotations

import hashlib
import os
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from local_brain import ollama, thai
from local_brain.chunking import chunk
from local_brain.config import PROJECT_ROOT, Settings, settings
from local_brain.loaders import load
from local_brain.store import Chunk, SeekDBUnavailable, Store

Progress = Callable[[str], None]


@dataclass
class IngestReport:
    scanned: int = 0
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    failed: int = 0
    chunks_written: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)
    seconds: float = 0.0


class NoText(ValueError):
    pass


def doc_path(path: Path | str) -> str:
    """absolute path แบบ forward slash — ใช้เป็นคีย์ใน docs และ chunk id

    ใช้ abspath ไม่ใช่ resolve(): ถ้าไดรฟ์หรือโฟลเดอร์เป็น junction/symlink, resolve() จะเปลี่ยน
    path เป็นปลายทางจริง ซึ่งไม่ตรงกับ path ที่ผู้ใช้ตั้งใน config/เห็นใน Explorer
    """
    p = os.path.abspath(os.fspath(path))
    if len(p) > 1 and p[1] == ":":
        p = p[0].upper() + p[1:]  # d:/x กับ D:/x ต้องเป็นคีย์เดียวกัน
    return p.replace("\\", "/")


def chunk_id(path: str, ord_: int) -> str:
    return hashlib.sha1(f"{path}#{ord_}".encode()).hexdigest()


def _is_hidden(entry: os.DirEntry) -> bool:
    if entry.name.startswith("."):
        return True
    try:
        attrs = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 0))


@dataclass
class ScanResult:
    files: list[Path]  # เรียงตาม doc_path
    roots: list[str]  # source ที่มีอยู่จริง (doc_path)
    failed_dirs: list[str]  # โฟลเดอร์ที่ scandir ไม่ผ่าน — ห้ามลบ docs ใต้โฟลเดอร์เหล่านี้
    errors: list[tuple[str, str]]


def resolve_source(src: str | os.PathLike) -> Path:
    """source แบบ relative อิง root ของ repo ไม่ใช่ cwd — Task Scheduler / MCP / เว็บ
    รันจากคนละ cwd ถ้าอิง cwd จะได้ doc_path ต่างกันแล้วลบ/เพิ่มทั้งคลังสลับไปมา"""
    p = Path(src).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return Path(os.path.abspath(p))


def scan(cfg: Settings) -> ScanResult:
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in cfg.ingest.extensions}
    excluded = {d.casefold() for d in cfg.ingest.exclude_dirs}
    files: dict[str, Path] = {}
    roots: list[str] = []
    failed_dirs: list[str] = []
    errors: list[tuple[str, str]] = []
    for src in cfg.ingest.sources:
        root = resolve_source(src)
        if not root.exists():
            errors.append((str(src), "source not found"))
            continue
        if root.is_file():
            if root.suffix.lower() in exts:
                files.setdefault(doc_path(root), root)
            roots.append(doc_path(root))
            continue
        roots.append(doc_path(root))
        stack = [root]
        while stack:
            d = stack.pop()
            try:
                entries = list(os.scandir(d))
            except OSError as exc:
                # อ่านโฟลเดอร์ไม่ได้ชั่วคราว (สิทธิ์/OneDrive offline/ล็อก) ≠ ไฟล์ถูกลบ
                failed_dirs.append(doc_path(d))
                errors.append((doc_path(d), f"scandir: {exc}"))
                continue
            for e in entries:
                if e.is_dir(follow_symlinks=False):
                    if e.name.casefold() in excluded or _is_hidden(e):
                        continue
                    stack.append(Path(e.path))
                elif e.is_file():
                    name = e.name
                    # ~$x.docx = ไฟล์ล็อกของ Word ที่เปิดค้างอยู่
                    if name.startswith((".", "~$")):
                        continue
                    if os.path.splitext(name)[1].lower() in exts:
                        p = Path(e.path)
                        files.setdefault(doc_path(p), p)
    ordered = [files[k] for k in sorted(files)]
    return ScanResult(ordered, roots, failed_dirs, errors)


def _under(path: str, roots: list[str]) -> bool:
    p = path.casefold()
    for r in roots:
        rc = r.casefold().rstrip("/")
        if p == rc or p.startswith(rc + "/"):
            return True
    return False


def _build_chunks(path: Path, dp: str, cfg: Settings, timing: dict) -> list[Chunk]:
    doc = load(path)
    if not doc.text.strip():
        if doc.kind == "pdf":
            raise NoText("no text (scanned PDF?)")
        return []
    drafts = chunk(doc.text, doc.title, cfg.ingest.chunk_chars, cfg.ingest.min_chunk_chars)
    if not drafts:
        return []
    texts = [d.text for d in drafts]
    t0 = time.perf_counter()
    vectors = ollama.embed_documents(texts, [doc.title] * len(texts), cfg=cfg)
    timing["embed_s"] += time.perf_counter() - t0
    timing["embed_n"] += len(texts)
    if len(vectors) != len(drafts):
        raise ollama.OllamaError(f"ได้เวกเตอร์ {len(vectors)} จาก {len(drafts)} chunk")
    return [
        Chunk(
            id=chunk_id(dp, d.ord),
            doc_path=dp,
            title=doc.title,
            section=d.section,
            ord=d.ord,
            text=d.text,
            text_tokens=thai.tokenize_for_index(d.text),
            embedding=v,
        )
        for d, v in zip(drafts, vectors)
    ]


MASS_DELETE_MIN = 5  # ลบได้ไม่จำกัดถ้าไม่เกินจำนวนนี้ต่อ source
MASS_DELETE_RATIO = 0.5  # เกินสัดส่วนนี้ของเอกสารใน source = น่าจะผิดปกติ ไม่ลบรอบนี้


def _plan_deletions(
    existing: dict, seen: set[str], scan_res: ScanResult, allow_mass_delete: bool
) -> tuple[list[str], list[tuple[str, str]]]:
    """เลือกเอกสารที่หายจากดิสก์ไปลบ · คืน (paths ที่ลบได้, errors ของ source ที่ระงับการลบ)"""
    to_delete: list[str] = []
    errors: list[tuple[str, str]] = []
    for root in scan_res.roots:
        in_root = [dp for dp in existing if _under(dp, [root])]
        gone = [
            dp
            for dp in in_root
            if dp not in seen and not _under(dp, scan_res.failed_dirs)
        ]
        too_many = len(gone) > MASS_DELETE_MIN and len(gone) > MASS_DELETE_RATIO * len(in_root)
        if too_many and not allow_mass_delete:
            msg = (
                f"skip delete: {len(gone)}/{len(in_root)} docs หายจาก source นี้ (>"
                f"{MASS_DELETE_RATIO:.0%}) — ดูเหมือนผิดปกติ ไม่ลบรอบนี้; "
                "ถ้าตั้งใจลบจริงให้รันด้วย allow_mass_delete=True"
            )
            errors.append((root, msg))
            continue
        to_delete.extend(gone)
    return sorted(set(to_delete)), errors


def run(
    cfg: Settings | None = None,
    full: bool = False,
    on_progress: Progress | None = None,
    *,
    allow_mass_delete: bool = False,
) -> IngestReport:
    cfg = cfg or settings()
    say: Progress = on_progress or (lambda _msg: None)
    t_start = time.perf_counter()
    report = IngestReport()
    store = Store(cfg)
    existing = store.list_docs()  # SeekDBUnavailable → ให้ผู้เรียกเห็นทันที

    scan_res = scan(cfg)
    files = scan_res.files
    for src, msg in scan_res.errors:
        report.errors.append((src, msg))
        say(f"! {src}: {msg}")
    report.scanned = len(files)
    say(
        f"scan: {len(files)} files in {len(scan_res.roots)} source(s) · table {store.table}"
        + (" · full" if full else "")
    )

    timing = {"embed_s": 0.0, "embed_n": 0}
    seen: set[str] = set()
    n = len(files)
    for i, path in enumerate(files, 1):
        dp = doc_path(path)
        seen.add(dp)
        try:
            rec = existing.get(dp)
            mtime = path.stat().st_mtime
            # mtime เท่าเดิม = ไม่ต้องอ่าน/hash (PDF ใหญ่ ๆ ทุก 30 นาที) · mtime ต่าง → hash เป็นตัวตัดสิน
            if rec is not None and not full and rec.mtime == mtime:
                report.unchanged += 1
                continue
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if rec is not None and rec.hash == digest and not full:
                report.unchanged += 1  # touch โดยเนื้อหาไม่เปลี่ยน — รอบหน้าจะ hash ซ้ำ (ไม่เป็นไร)
                continue
            status = "updated" if rec is not None else "added"
            chunks = _build_chunks(path, dp, cfg, timing)
            written = store.replace_doc(dp, digest, mtime, chunks)
        except (SeekDBUnavailable, httpx.ConnectError) as exc:
            # โครงสร้างพื้นฐานล่ม ทุกไฟล์ที่เหลือจะพังเหมือนกัน — หยุดเลย
            report.seconds = time.perf_counter() - t_start
            say(f"[{i}/{n}] abort  {dp}: {exc}")
            raise
        except Exception as exc:  # noqa: BLE001 — ไฟล์เดียวพังต้องไม่หยุดทั้งรอบ
            report.failed += 1
            msg = str(exc) if isinstance(exc, NoText) else f"{type(exc).__name__}: {exc}"
            report.errors.append((dp, msg))
            say(f"[{i}/{n}] failed  {dp}: {msg}")
            continue
        report.chunks_written += written
        if status == "added":
            report.added += 1
        else:
            report.updated += 1
        say(f"[{i}/{n}] {status:<7} {dp} ({written} chunks)")

    # เอกสารที่หายไปจากดิสก์ — ลบเฉพาะใต้ source ที่ยังมีอยู่ (ไดรฟ์หลุด ≠ ลบทั้งคลัง),
    # ไม่ลบใต้โฟลเดอร์ที่ scan ไม่ผ่าน และระงับถ้าหายพร้อมกันเกินครึ่ง
    to_delete, guard_errors = _plan_deletions(existing, seen, scan_res, allow_mass_delete)
    for src, msg in guard_errors:
        report.errors.append((src, msg))
        say(f"! {src}: {msg}")
    for dp in to_delete:
        try:
            store.delete_doc(dp)
            report.deleted += 1
            say(f"deleted  {dp}")
        except SeekDBUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            report.failed += 1
            report.errors.append((dp, f"delete: {type(exc).__name__}: {exc}"))

    report.seconds = time.perf_counter() - t_start
    rate = timing["embed_n"] / timing["embed_s"] if timing["embed_s"] else 0.0
    say(
        f"done: +{report.added} ~{report.updated} ={report.unchanged} -{report.deleted} "
        f"!{report.failed} · {report.chunks_written} chunks · embed {timing['embed_n']} chunks "
        f"in {timing['embed_s']:.1f}s ({rate:.2f}/s) · total {report.seconds:.1f}s"
    )
    return report
