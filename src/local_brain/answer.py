"""ให้ LLM เล็กสรุปคำตอบจาก chunk ที่ค้นเจอ — ตอบจากเอกสารเท่านั้น อ้างอิง [n] ทุกประโยค"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from local_brain import ollama
from local_brain.config import Settings, settings
from local_brain.search import Result, search
from local_brain.store import Store

NOT_FOUND = "ไม่พบในคลังข้อมูล"

SYSTEM_PROMPT = f"""คุณเป็นผู้ช่วยค้นข้อมูลจากคลังเอกสารส่วนตัว
กติกา:
1. ตอบเป็นภาษาไทย โดยใช้เฉพาะข้อมูลในส่วน "ข้อมูลอ้างอิง" เท่านั้น ห้ามเติมความรู้อื่น
2. ใส่เลขอ้างอิง เช่น [1] หรือ [2] ท้ายประโยคที่ใช้ข้อมูลจากแหล่งนั้น
3. ถ้าข้อมูลอ้างอิงไม่มีคำตอบ ให้ตอบเพียงว่า "{NOT_FOUND}"
4. ตอบสั้น กระชับ ไม่เกิน 5 ประโยค ชื่อเฉพาะ ตัวเลข และศัพท์เทคนิคให้คงตามต้นฉบับ"""


@dataclass
class AnswerEvent:
    """event ที่ stream ออกไป: kind = sources | text | done"""

    kind: str
    text: str = ""
    sources: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def source_dict(n: int, r: Result) -> dict:
    h = r.hit
    return {
        "n": n,
        "id": h.id,
        "doc_path": h.doc_path,
        "title": h.title,
        "section": h.section,
        "text": h.text,
        "score": round(r.score, 4),
    }


def build_messages(question: str, results: list[Result]) -> list[dict]:
    blocks = []
    for n, r in enumerate(results, start=1):
        h = r.hit
        head = f"[{n}] {h.title}" + (f" › {h.section}" if h.section and h.section != h.title else "")
        blocks.append(f"{head}\n{h.text.strip()}")
    context = "\n\n".join(blocks) if blocks else "(ไม่มี)"
    # โมเดลเล็กทำตามคำสั่งที่อยู่ท้ายสุดได้ดีกว่า system prompt → ย้ำกติกาอ้างอิงไว้ท้ายข้อความ
    user = (
        f"ข้อมูลอ้างอิง:\n{context}\n\nคำถาม: {question}\n\n"
        f"(ตอบจากข้อมูลอ้างอิงเท่านั้น ใส่เลข [n] ท้ายประโยคที่ใช้ข้อมูล ถ้าไม่มีคำตอบให้ตอบว่า \"{NOT_FOUND}\")"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def should_skip_llm(results: list[Result], floor: float) -> tuple[bool, float | None]:
    """ข้าม LLM เมื่อไม่มีผลเลย หรือความหมายห่างทุกตัว (sim < floor) และไม่มีตัวไหนตรงคำด้วย full-text
    (คำถามที่ระบุชื่อ/รหัสตรง ๆ อาจได้ cosine ต่ำ แต่ full-text เจอ — กรณีนั้นต้องให้ LLM อ่าน)"""
    best = max((r.vector_sim for r in results if r.vector_sim is not None), default=None)
    if not results:
        return True, best
    if floor <= 0 or best is None or best >= floor:
        return False, best
    return not any(r.fulltext_rank is not None for r in results), best


def ask(
    question: str,
    cfg: Settings | None = None,
    model: str | None = None,
    store: Store | None = None,
) -> Iterator[AnswerEvent]:
    cfg = cfg or settings()
    resp = search(question, k=cfg.answer.context_chunks, cfg=cfg, store=store)
    results = resp.results
    skip, best_sim = should_skip_llm(results, cfg.answer.min_vector_sim)
    if skip:
        # ไม่ส่ง sources เพราะไม่ได้ใช้ตอบ — กัน UI แสดงการ์ด "อ้างอิง" คู่กับคำว่าไม่พบ
        yield AnswerEvent("sources", sources=[])
        yield AnswerEvent("text", text=NOT_FOUND)
        yield AnswerEvent(
            "done",
            stats={"search_ms": resp.timings_ms, "skipped_llm": True, "best_vector_sim": best_sim},
        )
        return
    yield AnswerEvent("sources", sources=[source_dict(n, r) for n, r in enumerate(results, 1)])
    for ev in ollama.chat_stream(build_messages(question, results), cfg, model=model):
        if "text" in ev:
            yield AnswerEvent("text", text=ev["text"])
        elif ev.get("done"):
            yield AnswerEvent("done", stats={**ev["stats"], "search_ms": resp.timings_ms})
