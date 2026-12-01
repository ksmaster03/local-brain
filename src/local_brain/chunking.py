"""ตัดเอกสาร (markdown-ish) เป็น chunk ที่อ่านรู้เรื่องในตัวเอง

หลักการ:
- รู้จักหัวข้อ markdown → `section` = เส้นทางหัวข้อ เช่น "บทนำ › ติดตั้ง" (ไม่รวม H1 ที่ซ้ำกับชื่อเอกสาร)
- ไม่รวมข้อความข้าม H1/H2 คนละหัวข้อ · ภายในหัวข้อเดียวกันอัดย่อหน้าสั้น ๆ รวมกันจนเต็ม `chunk_chars`
- ทุก chunk ขึ้นต้นด้วยบรรทัดหัวข้อที่ใกล้ที่สุด (ไม่มี `#`) เพื่อให้ LLM รู้บริบท
- ย่อหน้ายาว: ตัดที่ขึ้นบรรทัด → จบประโยค (". " "? ") → ช่องว่าง → ขอบคำไทย (newmm) — ไม่ตัดกลางคำ
  (ภาษาไทยไม่มีจุด ช่องว่างจึงเป็นขอบ "ประโยค" หลัก)
- code fence ไม่ถูกตัด เว้นแต่ยาวเกิน 2×chunk_chars (ตัดตามบรรทัดแล้วครอบ fence ใหม่ทุกชิ้น)
- ชิ้นท้ายที่สั้นกว่า `min_chunk_chars` รวมเข้ากับชิ้นก่อนหน้าในหัวข้อเดียวกัน
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pythainlp.tokenize import word_tokenize

SECTION_SEP = " › "


@dataclass
class ChunkDraft:
    ord: int
    section: str
    text: str


# ---------- markdown parsing ----------
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")
_HAS_WORD_RE = re.compile(r"\w", re.UNICODE)


@dataclass
class _Event:
    kind: str  # "heading" | "para" | "code"
    text: str
    level: int = 0
    fence_open: str = ""
    fence_close: str = ""


def _parse(doc_text: str) -> list[_Event]:
    """แยกเป็น heading / ย่อหน้า (คั่นด้วยบรรทัดว่าง) / code fence — heading ใน code ไม่นับ"""
    lines = doc_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    events: list[_Event] = []
    para: list[str] = []

    def flush_para() -> None:
        if para:
            text = "\n".join(para).strip()
            if text:
                events.append(_Event("para", text))
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        fm = _FENCE_OPEN_RE.match(line)
        if fm:
            flush_para()
            fence = fm.group(1)
            close_re = re.compile(rf"^[ ]{{0,3}}{re.escape(fence[0])}{{{len(fence)},}}[ \t]*$")
            body: list[str] = []
            close = fence
            i += 1
            while i < len(lines):
                if close_re.match(lines[i]):
                    close = lines[i].strip()
                    break
                body.append(lines[i])
                i += 1
            i += 1  # ข้ามบรรทัดปิด (หรือหลุด EOF ถ้า fence ไม่ปิด)
            open_line = line.strip()
            events.append(
                _Event(
                    "code",
                    "\n".join([open_line, *body, close]),
                    fence_open=open_line,
                    fence_close=close,
                )
            )
            continue
        hm = _HEADING_RE.match(line)
        if hm:
            flush_para()
            events.append(_Event("heading", hm.group(2).strip(), level=len(hm.group(1))))
        elif line.strip():
            para.append(line)
        else:
            flush_para()
        i += 1
    flush_para()
    return events


# ---------- splitting long text without cutting words ----------
_SPLITTERS = [
    re.compile(r"(?<=\n)"),  # ขึ้นบรรทัด
    re.compile(r"(?<=[.?!。]\s)|(?<=[.?!][\"')\]]\s)"),  # จบประโยค
    re.compile(r"(?<=\s)(?=\S)"),  # ช่องว่าง (ขอบประโยค/วลีของภาษาไทย)
]


def _split_long(text: str, budget: int, level: int = 0) -> list[str]:
    """ตัดข้อความเป็นชิ้น ≤ budget โดยเลือกขอบที่แข็งแรงที่สุดก่อน · คืนชิ้นดิบ (ต่อกันได้ข้อความเดิม)"""
    if len(text) <= budget:
        return [text]
    if level < len(_SPLITTERS):
        parts = [p for p in _SPLITTERS[level].split(text) if p]
    elif level == len(_SPLITTERS):
        # ไม่มีช่องว่างเลย (ไทยยาวติดกัน) → ขอบคำจาก newmm
        parts = [p for p in word_tokenize(text, engine="newmm", keep_whitespace=True) if p]
    else:
        # คำเดียวยาวเกิน budget (เช่น URL/base64) — จำเป็นต้องตัดแข็ง
        return [text[i : i + budget] for i in range(0, len(text), budget)]
    if len(parts) <= 1:
        return _split_long(text, budget, level + 1)

    out: list[str] = []
    cur = ""
    for p in parts:
        if len(p) > budget:
            if cur:
                out.append(cur)
            sub = _split_long(p, budget, level + 1)
            out.extend(sub[:-1])
            cur = sub[-1]
        elif cur and len(cur) + len(p) > budget:
            out.append(cur)
            cur = p
        else:
            cur += p
    if cur:
        out.append(cur)
    return out


# ---------- packing ----------
@dataclass
class _Piece:
    group: int  # เปลี่ยนทุกครั้งที่เจอ H1/H2 — ห้ามรวมข้ามกลุ่ม
    section: str
    heading: str
    parts: list[str] = field(default_factory=list)

    def body_len(self) -> int:
        return sum(len(p) for p in self.parts) + 2 * max(len(self.parts) - 1, 0)

    def render(self) -> str:
        body = "\n\n".join(self.parts)
        return f"{self.heading}\n{body}" if self.heading else body


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


def chunk(doc_text: str, title: str, chunk_chars: int, min_chunk_chars: int) -> list[ChunkDraft]:
    chunk_chars = max(chunk_chars, 50)
    title_n = _norm(title)
    stack: list[tuple[int, str]] = []
    group = 0
    pieces: list[_Piece] = []
    cur: _Piece | None = None
    pending_heading: str | None = None  # หัวข้อย่อยที่รอแปะหน้าย่อหน้าถัดไป เมื่ออัดต่อใน chunk เดิม

    def new_piece() -> _Piece:
        visible = [t for lvl, t in stack if not (lvl == 1 and _norm(t) == title_n)]
        heading = stack[-1][1] if stack else title
        return _Piece(group, SECTION_SEP.join(visible), heading)

    def budget(p: _Piece) -> int:
        return max(chunk_chars - len(p.heading) - 1, chunk_chars // 2)

    def flush() -> None:
        nonlocal cur, pending_heading
        if cur is not None and cur.parts:
            pieces.append(cur)
        cur = None
        pending_heading = None

    def add_unit(unit: str) -> None:
        nonlocal cur, pending_heading
        if cur is None:
            cur = new_piece()
        if pending_heading is not None and cur.parts:
            candidate = f"{pending_heading}\n{unit}"
        else:
            candidate = unit
        if cur.parts and cur.body_len() + 2 + len(candidate) > budget(cur):
            flush()
            cur = new_piece()
            candidate = unit
        pending_heading = None
        cur.parts.append(candidate)

    for ev in _parse(doc_text):
        if ev.kind == "heading":
            while stack and stack[-1][0] >= ev.level:
                stack.pop()
            stack.append((ev.level, ev.text))
            if ev.level <= 2:
                group += 1
                flush()
            elif cur is not None and cur.body_len() >= min_chunk_chars:
                flush()
            elif cur is not None and cur.parts:
                # หัวข้อย่อย (H3+) ที่ chunk ปัจจุบันยังสั้น → อัดต่อ โดยแปะชื่อหัวข้อย่อยไว้หน้าเนื้อหา
                pending_heading = ev.text
            else:
                cur = None
            continue

        if ev.kind == "code":
            if len(ev.text) <= 2 * chunk_chars:
                add_unit(ev.text)
                continue
            inner = ev.text.split("\n", 1)[1].rsplit("\n", 1)[0] if "\n" in ev.text else ev.text
            wrap = len(ev.fence_open) + len(ev.fence_close) + 2
            for piece in _split_long(inner, max(chunk_chars - wrap, 20)):
                piece = piece.strip("\n")
                if piece.strip():
                    add_unit(f"{ev.fence_open}\n{piece}\n{ev.fence_close}")
            continue

        # paragraph
        if not _HAS_WORD_RE.search(ev.text):
            continue  # เส้นคั่น "---", "* * *" ฯลฯ
        probe = cur or new_piece()
        b = budget(probe)
        if len(ev.text) <= b:
            add_unit(ev.text)
        else:
            for piece in _split_long(ev.text, b):
                piece = piece.strip()
                if piece:
                    add_unit(piece)
    flush()

    pieces = _merge_small(pieces, chunk_chars, min_chunk_chars)
    drafts: list[ChunkDraft] = []
    for p in pieces:
        if not any(_HAS_WORD_RE.search(x) for x in p.parts):
            continue
        drafts.append(ChunkDraft(ord=len(drafts), section=p.section, text=p.render().strip()))
    return drafts


def _absorb(into: _Piece, other: _Piece, at_end: bool) -> None:
    """รวม other เข้า into · ถ้าคนละหัวข้อย่อย ให้แปะชื่อหัวข้อของ other ไว้หน้าเนื้อหาของมัน"""
    parts = list(other.parts)
    if other.section != into.section and parts:
        parts[0] = f"{other.heading}\n{parts[0]}"
    if at_end:
        into.parts.extend(parts)
    else:
        own = list(into.parts)
        if other.section != into.section and own:
            own[0] = f"{into.heading}\n{own[0]}"
        into.parts = parts + own
        into.section, into.heading = other.section, other.heading


def _merge_small(pieces: list[_Piece], chunk_chars: int, min_chars: int) -> list[_Piece]:
    limit = chunk_chars + min_chars

    def fits(a: _Piece, b: _Piece) -> bool:
        return a.section == b.section or a.body_len() + b.body_len() + len(b.heading) + 3 <= limit

    # รอบ 1: ชิ้นสั้นรวมเข้าชิ้นก่อนหน้าในกลุ่มเดียวกัน (หัวข้อเดียวกัน = รวมเสมอ)
    out: list[_Piece] = []
    for p in pieces:
        if out and p.body_len() < min_chars and out[-1].group == p.group and fits(out[-1], p):
            _absorb(out[-1], p, at_end=True)
        else:
            out.append(p)
    # รอบ 2: ชิ้นสั้นที่ขึ้นต้นกลุ่ม (ไม่มีชิ้นก่อนหน้าให้รวม) → รวมไปข้างหน้า
    final: list[_Piece] = []
    i = 0
    while i < len(out):
        p = out[i]
        nxt = out[i + 1] if i + 1 < len(out) else None
        if nxt is not None and p.body_len() < min_chars and nxt.group == p.group and fits(p, nxt):
            _absorb(nxt, p, at_end=False)
        else:
            final.append(p)
        i += 1
    return final
