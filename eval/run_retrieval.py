"""วัดคุณภาพการค้น (retrieval) ของ local-brain บนชุดคำถาม eval/questions.jsonl

ตัวอย่าง:
  uv run python eval/run_retrieval.py --embed embeddinggemma --dim 768 --modes hybrid,vector,fulltext --split dev -k 10
  uv run python eval/run_retrieval.py --dry-run --split all                 # ทดสอบ logic ด้วยผลค้นปลอม ไม่แตะ DB/Ollama
  uv run python eval/run_retrieval.py --compare eval/results/a.json eval/results/b.json
  uv run python eval/run_retrieval.py --compare "r.json:vector" "r.json:hybrid"   # เทียบสอง mode ในไฟล์เดียว

ผลลัพธ์: ตาราง markdown ทาง stdout + eval/results/retrieval-<embed>-<dim>-<split>-<timestamp>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import metrics

HITS_AT = (1, 3, 5)
METRIC_KEYS = [f"doc_hit@{n}" for n in HITS_AT] + [f"chunk_hit@{n}" for n in HITS_AT] + ["doc_mrr", "chunk_mrr"]
COMPARE_METRICS = ("doc_mrr", "doc_hit@1", "doc_hit@5", "chunk_mrr", "chunk_hit@5")

SearchFn = Callable[[str, str, int], object]  # (query, mode, k) -> SearchResponse-like


# ---------- I/O ----------
def load_questions(path: Path, split: str) -> list[dict]:
    qs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                q = json.loads(line)
                if split == "all" or q["split"] == split:
                    qs.append(q)
    return qs


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "x"


# ---------- per-question evaluation ----------
def evaluate_question(q: dict, resp, k: int) -> dict:
    results = list(getattr(resp, "results", []) or [])[:k]
    paths = [r.hit.doc_path for r in results]
    texts = [r.hit.text for r in results]
    sims = [r.vector_sim for r in results if r.vector_sim is not None]
    rec = {
        "id": q["id"],
        "type": q["type"],
        "split": q["split"],
        "question": q["question"],
        "negative": q["type"] == "negative",
        "n_results": len(results),
        "top1_vector_sim": results[0].vector_sim if results else None,
        "max_vector_sim": max(sims) if sims else None,
        "timings_ms": dict(getattr(resp, "timings_ms", {}) or {}),
    }
    doc_rels = metrics.doc_relevance(paths, q["gold_paths"])
    chunk_rels = metrics.chunk_relevance(texts, q["gold_snippets"])
    rec["results"] = [
        {
            "rank": i,
            "doc_path": r.hit.doc_path,
            "section": getattr(r.hit, "section", ""),
            "chunk_id": getattr(r.hit, "id", ""),
            "score": round(r.score, 6) if r.score is not None else None,
            "vector_sim": round(r.vector_sim, 4) if r.vector_sim is not None else None,
            "vector_rank": r.vector_rank,
            "fulltext_rank": r.fulltext_rank,
            "doc_rel": dr,
            "chunk_rel": cr,
            "text_preview": (r.hit.text or "")[:160],
        }
        for i, (r, dr, cr) in enumerate(zip(results, doc_rels, chunk_rels), start=1)
    ]
    if not rec["negative"]:
        for n in HITS_AT:
            rec[f"doc_hit@{n}"] = metrics.hit_at_k(doc_rels, n)
            rec[f"chunk_hit@{n}"] = metrics.hit_at_k(chunk_rels, n)
        rec["doc_mrr"] = metrics.mrr_at_k(doc_rels, k)
        rec["chunk_mrr"] = metrics.mrr_at_k(chunk_rels, k)
        rec["doc_first_rank"] = metrics.first_relevant_rank(doc_rels)
        rec["chunk_first_rank"] = metrics.first_relevant_rank(chunk_rels)
    return rec


def run_mode(questions: list[dict], mode: str, k: int, search_fn: SearchFn, progress: bool = True) -> list[dict]:
    out = []
    for i, q in enumerate(questions, start=1):
        t = time.perf_counter()
        try:
            resp = search_fn(q["question"], mode, k)
            rec = evaluate_question(q, resp, k)
        except Exception as exc:  # noqa: BLE001 — คำถามเดียวพังไม่ควรล้มทั้งรอบ — นับเป็นค้นไม่เจอ
            rec = evaluate_question(q, SimpleNamespace(results=[], timings_ms={}), k)
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["mode"] = mode
        rec["wall_ms"] = round((time.perf_counter() - t) * 1000)
        out.append(rec)
        if progress:
            print(f"\r  {mode}: {i}/{len(questions)}", end="", file=sys.stderr, flush=True)
    if progress:
        print(file=sys.stderr)
    return out


# ---------- aggregation ----------
def aggregate(records: list[dict]) -> dict:
    """summary[mode][type|'answerable'] = {n, metric: mean} + summary[mode]['_sim'] = distribution"""
    summary: dict = {}
    for mode in dict.fromkeys(r["mode"] for r in records):
        recs = [r for r in records if r["mode"] == mode]
        ans = [r for r in recs if not r["negative"]]
        neg = [r for r in recs if r["negative"]]
        groups: dict[str, list[dict]] = {}
        for r in ans:
            groups.setdefault(r["type"], []).append(r)
        groups["answerable"] = ans
        m: dict = {}
        for g, rs in groups.items():
            m[g] = {"n": len(rs), **{key: metrics.mean(r.get(key) for r in rs) for key in METRIC_KEYS}}
        pos_sims = [r["max_vector_sim"] for r in ans if r["max_vector_sim"] is not None]
        neg_sims = [r["max_vector_sim"] for r in neg if r["max_vector_sim"] is not None]
        floor, bacc = metrics.best_threshold(pos_sims, neg_sims)
        m["_sim"] = {
            "answerable_top1": metrics.distribution(r["top1_vector_sim"] for r in ans),
            "negative_top1": metrics.distribution(r["top1_vector_sim"] for r in neg),
            "answerable_max": metrics.distribution(pos_sims),
            "negative_max": metrics.distribution(neg_sims),
            "best_floor": floor,
            "best_floor_balanced_acc": bacc,
        }
        m["_errors"] = sum(1 for r in recs if r.get("error"))
        m["_median_wall_ms"] = metrics.median(r["wall_ms"] for r in recs)
        summary[mode] = m
    return summary


def _f(v, digits: int = 3) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def markdown_tables(summary: dict, k: int) -> str:
    lines = [
        f"| mode | type | n | doc@1 | doc@3 | doc@5 | chunk@1 | chunk@3 | chunk@5 | MRR@{k} doc | MRR@{k} chunk |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, m in summary.items():
        order = [g for g in ("fact", "paraphrase", "keyword", "english", "cross") if g in m] + ["answerable"]
        for g in order:
            s = m[g]
            name = f"**{g}**" if g == "answerable" else g
            cells = [_f(s[key]) for key in METRIC_KEYS]
            lines.append(f"| {mode} | {name} | {s['n']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "similarity ของ vector (max ใน top-k = ค่าที่ใช้ตั้ง floor ได้) · answerable vs negative",
        "",
        "| mode | answerable min / med / max | negative min / med / max | floor แนะนำ | balanced acc | errors | median ms |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for mode, m in summary.items():
        s = m["_sim"]
        a, n = s["answerable_max"], s["negative_max"]
        lines.append(
            f"| {mode} | {_f(a['min'])} / {_f(a['median'])} / {_f(a['max'])} "
            f"| {_f(n['min'])} / {_f(n['median'])} / {_f(n['max'])} "
            f"| {_f(s['best_floor'])} | {_f(s['best_floor_balanced_acc'], 2)} "
            f"| {m['_errors']} | {_f(m['_median_wall_ms'], 0)} |"
        )
    return "\n".join(lines)


# ---------- compare ----------
def _load_records(spec: str) -> tuple[str, dict[str, dict[str, dict]]]:
    """'file.json' หรือ 'file.json:mode' → (label, {mode: {qid: record}})"""
    path, mode = spec, None
    m = re.match(r"^(.*\.json):([A-Za-z_]+)$", spec)
    if m:
        path, mode = m.group(1), m.group(2)
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    by_mode: dict[str, dict[str, dict]] = {}
    for r in data["records"]:
        if mode is None or r["mode"] == mode:
            by_mode.setdefault(r["mode"], {})[r["id"]] = r
    if mode and mode not in by_mode:
        raise SystemExit(f"ไม่มี mode '{mode}' ใน {path}")
    return Path(path).name + (f":{mode}" if mode else ""), by_mode


def compare(spec_a: str, spec_b: str, n_boot: int = 2000, seed: int = 0) -> str:
    label_a, a = _load_records(spec_a)
    label_b, b = _load_records(spec_b)
    if len(a) == 1 and len(b) == 1:
        pairs = [(next(iter(a)), next(iter(b)))]
    else:
        pairs = [(mo, mo) for mo in a if mo in b]
    if not pairs:
        raise SystemExit("ไม่มี mode ที่ตรงกันให้เทียบ")
    lines = [
        f"A = {label_a} · B = {label_b} · ผลต่าง = B − A (paired bootstrap {n_boot} รอบ, 95% CI)",
        "",
        "| mode A → B | metric | n | A | B | B−A | 95% CI | ต่างจริง? |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for ma, mb in pairs:
        ra, rb = a[ma], b[mb]
        ids = [i for i in ra if i in rb and not ra[i]["negative"]]
        if not ids:
            continue
        for key in COMPARE_METRICS:
            va = [ra[i][key] for i in ids]
            vb = [rb[i][key] for i in ids]
            diffs = [y - x for x, y in zip(va, vb)]
            mean_d, lo, hi = metrics.bootstrap_ci(diffs, n=n_boot, seed=seed)
            sig = "ใช่" if (lo > 0 or hi < 0) else "ไม่"
            lines.append(
                f"| {ma} → {mb} | {key} | {len(ids)} | {_f(metrics.mean(va))} | {_f(metrics.mean(vb))} "
                f"| {mean_d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {sig} |"
            )
        worse = [i for i in ids if rb[i]["doc_mrr"] < ra[i]["doc_mrr"]]
        better = [i for i in ids if rb[i]["doc_mrr"] > ra[i]["doc_mrr"]]
        lines.append(f"| {ma} → {mb} | doc_mrr ดีขึ้น/แย่ลง | | | | | +{len(better)} / −{len(worse)} | |")
        if worse:
            lines.append(f"|  | แย่ลง: {', '.join(sorted(worse))} | | | | | | |")
    return "\n".join(lines)


# ---------- dry run ----------
def make_fake_search(questions: list[dict], corpus_root: Path, seed: int = 0) -> SearchFn:
    """ผลค้นปลอมที่ deterministic: ตัดไฟล์ใน corpus เป็นชิ้น 800 ตัวอักษร แล้วสุ่มอันดับ
    โดยให้ chunk ที่มี gold snippet โผล่ในอันดับสุ่ม (บางข้อหลุด top-k) — ใช้ทดสอบ pipeline เท่านั้น"""
    files = (
        sorted(p for p in corpus_root.rglob("*.md") if ".obsidian" not in p.parts) if corpus_root.is_dir() else []
    )
    chunks: list[SimpleNamespace] = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        dp = f.as_posix()
        for o in range(0, len(text), 800):
            # ซ้อน 100 ตัวอักษร กัน snippet ขาดตรงรอยต่อ
            piece = text[max(0, o - 100) : o + 800]
            cid = hashlib.sha1(f"{dp}#{o // 800}".encode()).hexdigest()
            chunks.append(SimpleNamespace(id=cid, doc_path=dp, title=f.stem, section="", ord=o // 800, text=piece))
    by_q = {q["question"]: q for q in questions}

    def fake(query: str, mode: str, k: int):
        q = by_q.get(query, {"id": query, "gold_snippets": [], "type": "negative"})
        rng = random.Random(f"{seed}|{q['id']}|{mode}")
        golds = [c for c in chunks if metrics.chunk_relevant(c.text, q["gold_snippets"])]
        others = [c for c in chunks if c not in golds]
        picked = rng.sample(others, min(k, len(others)))
        if golds and rng.random() < {"hybrid": 0.85, "vector": 0.7, "fulltext": 0.6}.get(mode, 0.7):
            picked.insert(rng.randrange(min(k, 5)), golds[0])
        picked = picked[:k]
        neg = q["type"] == "negative"
        results = []
        for rank, c in enumerate(picked, start=1):
            base = rng.uniform(0.35, 0.55) if neg else rng.uniform(0.5, 0.75)
            sim = None if mode == "fulltext" else round(base - 0.01 * rank, 4)
            results.append(
                SimpleNamespace(
                    hit=c,
                    score=1.0 / (60 + rank),
                    vector_rank=None if mode == "fulltext" else rank,
                    fulltext_rank=None if mode == "vector" else rank,
                    vector_sim=sim,
                )
            )
        return SimpleNamespace(query=query, results=results, timings_ms={"fake": 0})

    return fake


def make_real_search(args) -> SearchFn:
    from local_brain.config import load
    from local_brain.search import search
    from local_brain.store import Store

    search_over = {
        key: val
        for key, val in (
            ("rrf_k", args.rrf_k),
            ("top_k_vector", args.top_k_vector),
            ("top_k_fulltext", args.top_k_fulltext),
            ("fulltext_weight", args.fulltext_weight),
        )
        if val is not None
    }
    cfg = load(ollama={"embed": args.embed, "embed_dim": args.dim}, search=search_over)
    store = Store(cfg)
    st = store.stats()
    if st["chunks"] == 0:  # ตารางว่าง = ยังไม่ ingest รุ่น/มิตินี้ — ได้ 0 ทุกข้อแบบเงียบ ๆ ถ้าปล่อยรัน
        raise SystemExit(f"ตาราง {cfg.table} ยังว่าง — ingest ด้วย embed={args.embed} dim={args.dim} ก่อน")
    print(f"config: table={cfg.table} ({st['docs']} docs, {st['chunks']} chunks) search={cfg.search}", file=sys.stderr)

    def real(query: str, mode: str, k: int):
        return search(query, mode=mode, k=k, cfg=cfg, store=store)

    return real


# ---------- main ----------
def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embed", default="embeddinggemma")
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--modes", default="hybrid,vector,fulltext")
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--rrf-k", type=int, default=None)
    ap.add_argument("--top-k-vector", type=int, default=None)
    ap.add_argument("--top-k-fulltext", type=int, default=None)
    ap.add_argument("--fulltext-weight", type=float, default=None, help="น้ำหนัก RRF ฝั่ง full-text (vector = 1)")
    ap.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    ap.add_argument("--corpus", default="examples/sample-notes", help="ใช้เฉพาะ --dry-run")
    ap.add_argument("--dry-run", action="store_true", help="ผลค้นปลอม ไม่แตะ seekdb/Ollama")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="เทียบผลสองไฟล์ (file.json[:mode])")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args(argv)

    if args.compare:
        print(compare(*args.compare, n_boot=args.bootstrap))
        return 0

    if args.k < max(HITS_AT):
        ap.error(f"-k ต้อง ≥ {max(HITS_AT)}")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in ("hybrid", "vector", "fulltext")]
    if bad:
        ap.error(f"mode ไม่รู้จัก: {bad}")
    questions = load_questions(Path(args.questions), args.split)
    if not questions:
        ap.error("ไม่มีคำถามใน split นี้")

    search_fn = make_fake_search(questions, Path(args.corpus)) if args.dry_run else make_real_search(args)
    records: list[dict] = []
    t0 = time.perf_counter()
    for mode in modes:
        records += run_mode(questions, mode, args.k, search_fn)
    summary = aggregate(records)

    title = f"retrieval · embed={args.embed} dim={args.dim} split={args.split} k={args.k} n={len(questions)}"
    if args.dry_run:
        title += " · DRY-RUN (ผลปลอม)"
    print(f"\n## {title}\n")
    print(markdown_tables(summary, args.k))

    if not args.no_save:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        prefix = "retrieval-dryrun" if args.dry_run else "retrieval"
        out = out_dir / f"{prefix}-{slug(args.embed)}-{args.dim}-{args.split}-{stamp}.json"
        payload = {
            "kind": "retrieval",
            "dry_run": args.dry_run,
            "created": datetime.now().isoformat(timespec="seconds"),
            "seconds": round(time.perf_counter() - t0, 1),
            "config": {
                "embed": args.embed,
                "dim": args.dim,
                "modes": modes,
                "split": args.split,
                "k": args.k,
                "rrf_k": args.rrf_k,
                "top_k_vector": args.top_k_vector,
                "top_k_fulltext": args.top_k_fulltext,
                "questions": str(args.questions),
            },
            "summary": summary,
            "records": records,
        }
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
        print(f"\nบันทึก: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
