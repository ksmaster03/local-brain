"""อ่านไฟล์ (.md .txt .pdf .docx) → ข้อความแบบ markdown (หัวข้อเป็นบรรทัด `#`) + ชื่อเอกสาร"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class LoadedDoc:
    title: str
    text: str
    kind: str  # "md" | "txt" | "pdf" | "docx"


class UnsupportedFile(ValueError):
    pass


def load(path: Path) -> LoadedDoc:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".md", ".markdown"):
        return _load_markdown(path, "md")
    if ext == ".txt":
        return _load_markdown(path, "txt")
    if ext == ".pdf":
        return _load_pdf(path)
    if ext == ".docx":
        return _load_docx(path)
    raise UnsupportedFile(f"ไม่รองรับนามสกุล {ext}")


# ---------- text / markdown ----------
def _decode(data: bytes) -> str:
    # utf-8-sig ครอบทั้ง utf-8 ธรรมดาและมี BOM · cp874 = ไฟล์ไทยเก่า (TIS-620/Windows-874)
    for enc in ("utf-8-sig", "cp874"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\n(.*?)\n(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.DOTALL)
_FM_TITLE_RE = re.compile(r"^title[ \t]*:[ \t]*(.+?)[ \t]*$", re.MULTILINE | re.IGNORECASE)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_OBSIDIAN_COMMENT_RE = re.compile(r"%%.*?%%", re.DOTALL)
_WIKILINK_RE = re.compile(r"(!?)\[\[([^\]\|]*?)(?:\|([^\]]*))?\]\]")
_H1_RE = re.compile(r"^#[ \t]+(.+?)[ \t#]*$", re.MULTILINE)
_EMBED_FILE_RE = re.compile(
    r"\.(png|jpe?g|gif|webp|svg|bmp|pdf|mp3|mp4|webm|wav|ogg|excalidraw)$", re.IGNORECASE
)


def _wikilink(m: re.Match) -> str:
    embed, target, alias = m.group(1), m.group(2).strip(), m.group(3)
    if alias and alias.strip():
        return alias.strip()
    target = target.split("#", 1)[0].strip() or target.lstrip("#").strip()
    if embed and _EMBED_FILE_RE.search(target):
        return ""  # ![[รูป.png]] ไม่มีข้อความให้ค้น
    return target.rsplit("/", 1)[-1]


def _strip_quotes(s: str) -> str:
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1]
    return s


_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")


def _map_outside_code(text: str, fn) -> str:
    """ใช้ fn กับข้อความนอก fenced code block เท่านั้น (โค้ดคงไว้ตามเดิมทุกตัวอักษร)"""
    lines = text.split("\n")
    out: list[str] = []
    prose: list[str] = []

    def flush() -> None:
        if prose:
            out.append(fn("\n".join(prose)))
            prose.clear()

    i = 0
    while i < len(lines):
        m = _FENCE_OPEN_RE.match(lines[i])
        if not m:
            prose.append(lines[i])
            i += 1
            continue
        flush()
        fence = m.group(1)
        close_re = re.compile(rf"^[ ]{{0,3}}{re.escape(fence[0])}{{{len(fence)},}}[ \t]*$")
        block = [lines[i]]
        i += 1
        while i < len(lines):
            block.append(lines[i])
            i += 1
            if close_re.match(block[-1]):
                break
        out.append("\n".join(block))
    flush()
    return "\n".join(out)


def _strip_md_comments(text: str) -> str:
    text = _HTML_COMMENT_RE.sub("", text)
    return _OBSIDIAN_COMMENT_RE.sub("", text)


def clean_markdown(text: str, kind: str = "md") -> tuple[str, str | None]:
    """ลอก front-matter / wikilink (+ comment เฉพาะ .md) นอก code fence
    · คืน (ข้อความ, title จาก front-matter หรือ None)"""
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    fm_title = None
    m = _FRONT_MATTER_RE.match(text)
    if m:
        tm = _FM_TITLE_RE.search(m.group(1))
        if tm:
            fm_title = _strip_quotes(tm.group(1).strip()).strip() or None
        text = text[m.end() :]
    if kind == "md":
        # .txt ไม่ใช่ markdown: "100%% … 50%%" หรือ "<!--" ในไฟล์ข้อความต้องอยู่ครบ
        text = _map_outside_code(text, _strip_md_comments)
    text = _map_outside_code(text, lambda s: _WIKILINK_RE.sub(_wikilink, s))
    return text.strip(), fm_title


def _first_h1(text: str) -> str | None:
    in_code = False
    for line in text.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
            continue
        if not in_code:
            m = _H1_RE.match(line)
            if m:
                return m.group(1).strip()
    return None


def _load_markdown(path: Path, kind: str) -> LoadedDoc:
    text, fm_title = clean_markdown(_decode(path.read_bytes()), kind)
    title = fm_title or _first_h1(text) or path.stem
    return LoadedDoc(title=title, text=text, kind=kind)


# ---------- pdf ----------
def _load_pdf(path: Path) -> LoadedDoc:
    import pymupdf

    pages: list[str] = []
    with pymupdf.open(path) as doc:
        meta_title = ((doc.metadata or {}).get("title") or "").strip()
        n_pages = doc.page_count
        for page in doc:
            blocks = page.get_text("blocks", sort=True)
            texts = [b[4].strip() for b in blocks if len(b) > 6 and b[6] == 0 and b[4].strip()]
            if texts:
                pages.append("\n\n".join(texts))
    text = "\n\n".join(pages)
    # PDF สแกน (มีแต่รูป) ดึงข้อความได้แทบไม่มี → คืนว่าง ให้ ingest บันทึกเป็น error
    if len(re.sub(r"\s+", "", text)) < max(20, 5 * n_pages):
        text = ""
    title = meta_title if _usable_meta_title(meta_title) else path.stem
    return LoadedDoc(title=title, text=text, kind="pdf")


def _usable_meta_title(t: str) -> bool:
    if len(t) < 3:
        return False
    low = t.lower()
    return not (low.startswith(("microsoft word -", "untitled")) or low.endswith((".doc", ".docx", ".pdf")))


# ---------- docx ----------
_HEADING_STYLE_RE = re.compile(r"^heading\s*(\d)$", re.IGNORECASE)


def _heading_level(paragraph) -> int:
    style = paragraph.style
    for name in (getattr(style, "name", None), getattr(style, "style_id", None)):
        if name:
            m = _HEADING_STYLE_RE.match(name.strip())
            if m:
                return min(int(m.group(1)), 6)
    return 0


def _is_title_style(paragraph) -> bool:
    style = paragraph.style
    return any((n or "").strip().lower() == "title" for n in (getattr(style, "name", None), getattr(style, "style_id", None)))


def _table_text(table) -> str:
    rows: list[str] = []
    for row in table.rows:
        cells: list[str] = []
        seen = set()
        for cell in row.cells:
            # cell ที่ merge กัน python-docx คืนซ้ำหลายครั้ง (อ้าง _tc ตัวเดียวกัน)
            if id(cell._tc) in seen:
                continue
            seen.add(id(cell._tc))
            cells.append(" ".join(cell.text.split()))
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _load_docx(path: Path) -> LoadedDoc:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(path))
    title = (d.core_properties.title or "").strip()
    first_h1 = None
    blocks: list[str] = []
    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(el, d)
            text = p.text.strip()
            if not text:
                continue
            level = _heading_level(p)
            if _is_title_style(p):
                title = title or text
                blocks.append(f"# {text}")
            elif level:
                if level == 1 and first_h1 is None:
                    first_h1 = text
                blocks.append(f"{'#' * level} {text}")
            elif (p.style.name or "").lower().startswith("list"):
                blocks.append(f"- {text}")
            else:
                blocks.append(text)
        elif tag == "tbl":
            t = _table_text(Table(el, d))
            if t:
                blocks.append(t)
    return LoadedDoc(title=title or first_h1 or path.stem, text="\n\n".join(blocks), kind="docx")
