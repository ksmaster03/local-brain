"""วัดคุณภาพคำตอบของ LLM เล็ก (ผ่าน local_brain.answer.ask) บนชุดคำถาม eval/questions.jsonl

ตัวอย่าง:
  uv run python eval/run_answers.py --llm qwen3.5:2b --split test
  uv run python eval/run_answers.py --llm qwen3.5:2b,qwen3:1.7b,qwen3.5:0.8b --split test --limit 5
  uv run python eval/run_answers.py --llm fake-a,fake-b --split all --dry-run     # ทดสอบ logic ไม่แตะ DB/Ollama

ให้คะแนนแบบ keyword (ประมาณการ — ดู eval/README.md):
  answerable ถูก = มี answer_keywords ครบ และไม่ตอบว่า "ไม่พบในคลังข้อมูล"
  negative   ถูก = ตอบว่า "ไม่พบในคลังข้อมูล"
ผลลัพธ์: ตาราง markdown ทาง stdout + eval/results/answers-<models>-<split>-<timestamp>.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import metrics

AskFn = Callable[[str, str], Iterable]  # (question, model) -> iterator ของ AnswerEvent-like (kind, text, sources, stats)
UnloadFn = Callable[[str], None]
STAT_KEYS = ("prompt_tokens", "prompt_tok_s", "output_tokens", "output_tok_s", "load_s", "total_s")


def load_questions(path: Path, split: str, limit: int | None) -> list[dict]:
    qs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                q = json.loads(line)
                if split == "all" or q["split"] == split:
                    qs.append(q)
    return qs[:limit] if limit else qs


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", s.lower()).strip("-") or "x"


# ---------- per-question ----------
def collect(events: Iterable) -> tuple[str, list[dict], dict]:
    """รวม event stream → (answer_text, sources, stats)"""
    text_parts: list[str] = []
    sources: list[dict] = []
    stats: dict = {}
    for ev in events:
        if ev.kind == "sources":
            sources = list(ev.sources or [])
        elif ev.kind == "text":
            text_parts.append(ev.text or "")
        elif ev.kind == "done":
            stats = dict(ev.stats or {})
    return "".join(text_parts), sources, stats


def score(q: dict, answer: str, sources: list[dict]) -> dict:
    negative = q["type"] == "negative"
    n_src = len(sources)
    rec = {
        "keyword_ok": None if negative else metrics.keyword_ok(answer, q["answer_keywords"]),
        "cited": metrics.cited(answer, n_src),
        "citations": metrics.citations(answer),
        "abstained": metrics.abstained(answer),
        "correct": metrics.answer_correct(answer, q["answer_keywords"], negative),
        "n_sources": n_src,
    }
    if negative:
        rec["retrieval_had_gold"] = None
        rec["retrieval_doc_hit"] = None
    else:
        rec["retrieval_had_gold"] = any(metrics.chunk_relevance([s.get("text", "") for s in sources], q["gold_snippets"]))
        rec["retrieval_doc_hit"] = any(metrics.doc_relevance([s.get("doc_path", "") for s in sources], q["gold_paths"]))
    return rec


def run_model(model: str, questions: list[dict], ask_fn: AskFn, progress: bool = True) -> list[dict]:
    out = []
    for i, q in enumerate(questions, start=1):
        t = time.perf_counter()
        rec = {"model": model, "id": q["id"], "type": q["type"], "split": q["split"], "question": q["question"]}
        try:
            answer, sources, stats = collect(ask_fn(q["question"], model))
        except Exception as exc:  # noqa: BLE001 — ข้อเดียวพัง (เช่น timeout) ไม่ล้มทั้งรอบ — นับเป็นผิด
            answer, sources, stats = "", [], {}
            rec["error"] = f"{type(exc).__name__}: {exc}"
        wall = time.perf_counter() - t
        rec["answer"] = answer
        rec["sources"] = [
            {"n": s.get("n"), "doc_path": s.get("doc_path"), "section": s.get("section"), "score": s.get("score")}
            for s in sources
        ]
        rec["stats"] = {key: stats.get(key) for key in STAT_KEYS}
        rec["stats"]["search_ms"] = stats.get("search_ms")
        rec["wall_s"] = round(wall, 2)
        rec.update(score(q, answer, sources))
        if rec.get("error"):
            rec["correct"] = False
        out.append(rec)
        if progress:
            mark = "✓" if rec["correct"] else "✗"
            print(f"\r  {model}: {i}/{len(questions)} {mark}", end="", file=sys.stderr, flush=True)
    if progress:
        print(file=sys.stderr)
    return out


# ---------- aggregation ----------
def _rate(flags: Iterable[bool | None]) -> tuple[float | None, int]:
    vals = [bool(f) for f in flags if f is not None]
    return (sum(vals) / len(vals) if vals else None), len(vals)


def aggregate(records: list[dict]) -> dict:
    summary: dict = {}
    for model in dict.fromkeys(r["model"] for r in records):
        rs = [r for r in records if r["model"] == model]
        ans = [r for r in rs if r["type"] != "negative"]
        neg = [r for r in rs if r["type"] == "negative"]
        answered = [r for r in ans if not r["abstained"] and not r.get("error")]
        with_gold = [r for r in ans if r["retrieval_had_gold"]]
        no_gold = [r for r in ans if not r["retrieval_had_gold"]]
        # total_s จาก Ollama (ไม่มีเมื่อ search ว่าง/พัง) → fallback เป็น wall_s
        totals = [r["stats"]["total_s"] if r["stats"].get("total_s") is not None else r["wall_s"] for r in rs]
        acc, n_ans = _rate(r["correct"] for r in ans)
        neg_ok, n_neg = _rate(r["correct"] for r in neg)
        cite, n_cited = _rate(r["cited"] for r in answered)
        by_type = {}
        for t in dict.fromkeys(r["type"] for r in rs):
            by_type[t] = _rate(r["correct"] for r in rs if r["type"] == t)[0]
        summary[model] = {
            "n": len(rs),
            "accuracy_answerable": acc,
            "n_answerable": n_ans,
            "abstain_correct_negative": neg_ok,
            "n_negative": n_neg,
            "false_abstain_rate": _rate(r["abstained"] for r in ans)[0],
            "citation_rate": cite,
            "n_answered": n_cited,
            "retrieval_had_gold_rate": _rate(r["retrieval_had_gold"] for r in ans)[0],
            # แยกความผิดของ retrieval ออกจาก LLM
            "accuracy_given_gold_retrieved": _rate(r["correct"] for r in with_gold)[0],
            "n_gold_retrieved": len(with_gold),
            "accuracy_without_gold": _rate(r["correct"] for r in no_gold)[0],
            "n_without_gold": len(no_gold),
            "accuracy_by_type": by_type,
            "median_total_s": metrics.median(totals),
            "p90_total_s": metrics.percentile(totals, 90),
            "median_output_tok_s": metrics.median(r["stats"].get("output_tok_s") for r in rs),
            "median_prompt_tok_s": metrics.median(r["stats"].get("prompt_tok_s") for r in rs),
            "median_prompt_tokens": metrics.median(r["stats"].get("prompt_tokens") for r in rs),
            "max_load_s": max((r["stats"].get("load_s") or 0.0 for r in rs), default=None),
            "errors": sum(1 for r in rs if r.get("error")),
        }
    return summary


def _f(v, digits: int = 2, pct: bool = False) -> str:
    if v is None:
        return "-"
    return f"{v * 100:.0f}%" if pct else f"{v:.{digits}f}"


def markdown_tables(summary: dict) -> str:
    lines = [
        (
            "| model | acc answerable | abstain ถูก (neg) | ปฏิเสธผิด | cite rate | retrieval มี gold "
            "| acc เมื่อมี gold | median s | p90 s | median out tok/s | median prompt tok | errors |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, s in summary.items():
        lines.append(
            f"| {model} | {_f(s['accuracy_answerable'], pct=True)} ({s['n_answerable']}) "
            f"| {_f(s['abstain_correct_negative'], pct=True)} ({s['n_negative']}) "
            f"| {_f(s['false_abstain_rate'], pct=True)} "
            f"| {_f(s['citation_rate'], pct=True)} "
            f"| {_f(s['retrieval_had_gold_rate'], pct=True)} "
            f"| {_f(s['accuracy_given_gold_retrieved'], pct=True)} ({s['n_gold_retrieved']}) "
            f"| {_f(s['median_total_s'], 1)} | {_f(s['p90_total_s'], 1)} "
            f"| {_f(s['median_output_tok_s'], 1)} | {_f(s['median_prompt_tokens'], 0)} | {s['errors']} |"
        )
    types = list(dict.fromkeys(t for s in summary.values() for t in s["accuracy_by_type"]))
    lines += ["", "| model | " + " | ".join(types) + " |", "|---|" + "---:|" * len(types)]
    for model, s in summary.items():
        lines.append(f"| {model} | " + " | ".join(_f(s["accuracy_by_type"].get(t), pct=True) for t in types) + " |")
    return "\n".join(lines)


# ---------- backends ----------
def make_real(args) -> tuple[AskFn, UnloadFn]:
    from local_brain import ollama
    from local_brain.answer import NOT_FOUND, ask
    from local_brain.config import load

    if NOT_FOUND != metrics.NOT_FOUND:
        raise SystemExit(f"NOT_FOUND ไม่ตรงกัน: answer.py={NOT_FOUND!r} metrics.py={metrics.NOT_FOUND!r}")
    over = {}
    if args.embed:
        over["ollama"] = {"embed": args.embed, **({"embed_dim": args.dim} if args.dim else {})}
    cfg = load(**over)
    from local_brain.store import Store

    st = Store(cfg).stats()
    if st["chunks"] == 0:  # ตารางว่าง → ทุกข้อจะตอบ "ไม่พบ" แล้ว negative ดูดีเกินจริง
        raise SystemExit(f"ตาราง {cfg.table} ยังว่าง — ingest ก่อนรัน (หรือระบุ --embed/--dim ให้ตรงกับ index)")
    print(f"config: table={cfg.table} ({st['chunks']} chunks) context_chunks={cfg.answer.context_chunks}", file=sys.stderr)

    def ask_fn(question: str, model: str):
        return ask(question, cfg=cfg, model=model)

    def unload_fn(model: str) -> None:
        ollama.unload(model, cfg)

    return ask_fn, unload_fn


def make_fake(questions: list[dict]) -> tuple[AskFn, UnloadFn]:
    """คำตอบปลอมที่ deterministic — ครอบคลุมทุกกรณีของการให้คะแนน (ถูก/ขาด keyword/ปฏิเสธผิด/ไม่อ้างอิง)"""
    by_q = {q["question"]: q for q in questions}

    def ask_fn(question: str, model: str) -> Iterator:
        q = by_q[question]
        rng = random.Random(f"{model}|{q['id']}")
        gold_text = " ".join(q["gold_snippets"])
        sources = [
            {"n": 1, "id": "x1", "doc_path": (q["gold_paths"] or ["D:/fake/other.md"])[0], "section": "",
             "text": gold_text if rng.random() < 0.8 else "ข้อความอื่น", "score": 0.03},
            {"n": 2, "id": "x2", "doc_path": "D:/fake/other.md", "section": "", "text": "อื่น ๆ", "score": 0.02},
        ]
        yield SimpleNamespace(kind="sources", text="", sources=sources, stats={})
        r = rng.random()
        if q["type"] == "negative":
            text = metrics.NOT_FOUND if r < 0.7 else "น่าจะประมาณนี้ครับ [1]"
        elif r < 0.6:
            text = "ตามเอกสาร " + " ".join(k.split("|")[0] for k in q["answer_keywords"]) + " [1]"
        elif r < 0.75:
            text = "ตามเอกสาร " + " ".join(k.split("|")[0] for k in q["answer_keywords"])  # ไม่อ้างอิง
        elif r < 0.9:
            text = "คำตอบที่ไม่มีคำสำคัญ [2]"
        else:
            text = metrics.NOT_FOUND
        for i in range(0, len(text), 7):
            yield SimpleNamespace(kind="text", text=text[i : i + 7], sources=[], stats={})
        yield SimpleNamespace(
            kind="done", text="", sources=[],
            stats={"prompt_tokens": 600, "prompt_tok_s": 120.0, "output_tokens": 40,
                   "output_tok_s": round(rng.uniform(8, 20), 1), "load_s": 0.0,
                   "total_s": round(rng.uniform(2, 9), 2), "search_ms": {"fake": 0}},
        )

    return ask_fn, lambda model: None


# ---------- main ----------
def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default="qwen3.5:2b", help="คั่นหลายรุ่นด้วย ,")
    ap.add_argument("--split", choices=("dev", "test", "all"), default="test")
    ap.add_argument("--limit", type=int, default=None, help="ใช้แค่ N ข้อแรกของ split")
    ap.add_argument("--embed", default=None, help="override embedding (ต้องตรงกับ index ที่ ingest ไว้)")
    ap.add_argument("--dim", type=int, default=None)
    ap.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    ap.add_argument("--dry-run", action="store_true", help="คำตอบปลอม ไม่แตะ seekdb/Ollama")
    ap.add_argument("--no-unload", action="store_true", help="ไม่ปล่อยโมเดลออกจาก RAM หลังรันแต่ละรุ่น")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args(argv)

    models = [m.strip() for m in args.llm.split(",") if m.strip()]
    questions = load_questions(Path(args.questions), args.split, args.limit)
    if not questions:
        ap.error("ไม่มีคำถามใน split นี้")
    ask_fn, unload_fn = make_fake(questions) if args.dry_run else make_real(args)

    records: list[dict] = []
    t0 = time.perf_counter()
    for model in models:
        try:
            records += run_model(model, questions, ask_fn)
        finally:
            if not args.no_unload:
                try:
                    unload_fn(model)  # ไม่ให้โมเดลกอง RAM ข้ามรุ่น (เป้า ≤ 8 GB)
                except Exception as exc:  # noqa: BLE001
                    print(f"unload {model} ไม่สำเร็จ: {exc}", file=sys.stderr)
    summary = aggregate(records)

    title = f"answers · split={args.split} n={len(questions)}"
    if args.dry_run:
        title += " · DRY-RUN (คำตอบปลอม)"
    print(f"\n## {title}\n")
    print(markdown_tables(summary))
    print("\nหมายเหตุ: ให้คะแนนด้วย keyword — เป็นค่าประมาณ ดูคำตอบจริงใน JSON ก่อนสรุป")

    if not args.no_save:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        prefix = "answers-dryrun" if args.dry_run else "answers"
        tag = slug("+".join(models))[:60]
        out = out_dir / f"{prefix}-{tag}-{args.split}-{stamp}.json"
        payload = {
            "kind": "answers",
            "dry_run": args.dry_run,
            "created": datetime.now().isoformat(timespec="seconds"),
            "seconds": round(time.perf_counter() - t0, 1),
            "config": {"models": models, "split": args.split, "limit": args.limit,
                       "embed": args.embed, "dim": args.dim, "questions": str(args.questions)},
            "summary": summary,
            "records": records,
        }
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
        print(f"\nบันทึก: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
