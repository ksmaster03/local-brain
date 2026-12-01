"""unit tests ของ eval/metrics.py + logic ของ runner (ไม่แตะ seekdb / Ollama)"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


def _load(name: str):
    # eval/ ไม่ใช่ package — โหลดตาม path ด้วยชื่อเฉพาะ กันชนกับโมดูลอื่นชื่อ metrics
    if str(EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(EVAL_DIR))
    spec = importlib.util.spec_from_file_location(f"lb_eval_{name}", EVAL_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load("metrics")


# ---------- normalisation ----------
def test_normalize_nfc_and_whitespace():
    decomposed = "e\u0301"  # é แบบแยกส่วน
    assert M.normalize_strict(f"  caf{decomposed}\n\t ok ") == "caf\u00e9 ok"
    assert M.normalize("A  **Bold**  `code`\u200b") == "a bold code"


def test_norm_path_case_and_slashes():
    assert M.norm_path("D:\\Project\\llm-wiki\\rag.md") == M.norm_path("d:/project/LLM-wiki/rag.md")
    assert M.norm_path("D:/a//b/") == "d:/a/b"


# ---------- relevance ----------
def test_doc_relevance_case_insensitive():
    gold = ["D:/Project/llm-wiki/techniques/rag.md"]
    rels = M.doc_relevance(
        ["d:\\project\\llm-wiki\\techniques\\RAG.md", "D:/Project/llm-wiki/techniques/mcp.md"], gold
    )
    assert rels == [True, False]
    assert M.doc_relevant("D:/x.md", []) is False


def test_chunk_relevance_markup_and_whitespace_insensitive():
    snippet = "สูงสุด **4 breakpoints** ต่อ request"
    chunk_md = "- สูงสุด **4 breakpoints**\n  ต่อ request ครับ"
    chunk_plain = "สูงสุด 4 breakpoints ต่อ request"
    assert M.chunk_relevance([chunk_md, chunk_plain, "อย่างอื่น"], [snippet]) == [True, True, False]
    assert M.chunk_relevant("anything", []) is False
    assert M.chunk_relevant("ข้อความไทยที่มีวรรณยุกต์", ["ไทยที่มีวรรณยุกต์"]) is True


# ---------- ranking ----------
@pytest.mark.parametrize(
    "rels,k,hit,mrr",
    [
        ([True, False, False], 1, 1.0, 1.0),
        ([False, True, False], 1, 0.0, 0.0),
        ([False, True, False], 3, 1.0, 0.5),
        ([False, False, False, True], 3, 0.0, 0.0),
        ([False, False, False, True], 10, 1.0, 0.25),
        ([], 5, 0.0, 0.0),
    ],
)
def test_hit_and_mrr(rels, k, hit, mrr):
    assert M.hit_at_k(rels, k) == hit
    assert M.mrr_at_k(rels, k) == pytest.approx(mrr)


def test_first_relevant_rank():
    assert M.first_relevant_rank([False, False, True]) == 3
    assert M.first_relevant_rank([False]) is None


# ---------- answer scoring ----------
def test_keyword_ok_alternatives_and_case():
    ans = "ใช้ Parameterized Query ครับ [1]"
    assert M.keyword_ok(ans, ["parameterized|prepared"])
    assert not M.keyword_ok(ans, ["parameterized", "ORM"])
    assert M.keyword_ok("context 200K และ 4,096 token", ["200K|200,000", "4096|4,096"])
    assert M.keyword_ok("อะไรก็ได้", [])


def test_keyword_ok_nfc():
    # คีย์เวิร์ดแบบ precomposed ต้องจับคำตอบแบบ decomposed ได้
    assert M.keyword_ok("cafe\u0301 latte", ["caf\u00e9"])


def test_citations_and_cited():
    assert M.citations("ก [1] ข [2, 3] ค [10]") == [1, 2, 3, 10]
    assert M.cited("ตอบ [2]", 3)
    assert not M.cited("ตอบ [4]", 3)
    assert not M.cited("ตอบ [0]", 3)
    assert not M.cited("ไม่มีอ้างอิง", 3)
    assert not M.cited("ตอบ [1]", 0)


def test_abstained_and_correct():
    assert M.abstained("ไม่พบในคลังข้อมูล")
    assert M.abstained("ขออภัย ไม่พบในคลังข้อมูล ครับ")
    assert not M.abstained("พบว่า 40%")
    # negative ถูกเมื่อปฏิเสธ
    assert M.answer_correct("ไม่พบในคลังข้อมูล", [], negative=True)
    assert not M.answer_correct("Gemini มี 1M token", [], negative=True)
    # answerable ถูกเมื่อ keyword ครบและไม่ปฏิเสธ
    assert M.answer_correct("ใช้ cascade [1]", ["cascade"], negative=False)
    assert not M.answer_correct("cascade แต่ ไม่พบในคลังข้อมูล", ["cascade"], negative=False)
    assert not M.answer_correct("ไม่รู้", ["cascade"], negative=False)


# ---------- stats ----------
def test_percentile_median_distribution():
    vals = [1, 2, 3, 4, 5, None]
    assert M.percentile(vals, 50) == 3
    assert M.percentile(vals, 90) == pytest.approx(4.6)
    assert M.percentile([], 90) is None
    assert M.median([3, None, 1, 2]) == 2
    assert M.distribution([0.2, None, 0.8, 0.5]) == {"n": 3, "min": 0.2, "median": 0.5, "max": 0.8}
    assert M.distribution([])["n"] == 0
    assert M.mean([1, None, 3]) == 2
    assert M.mean([]) is None


def test_bootstrap_ci_deterministic_and_brackets_mean():
    diffs = [0.0, 0.5, 1.0, 0.0, 0.25, 0.0, 1.0, 0.0]
    a = M.bootstrap_ci(diffs, n=500, seed=0)
    b = M.bootstrap_ci(diffs, n=500, seed=0)
    assert a == b
    mean, lo, hi = a
    assert mean == pytest.approx(sum(diffs) / len(diffs))
    assert lo <= mean <= hi


def test_bootstrap_ci_zero_and_clear_effect():
    assert M.bootstrap_ci([0.0] * 10, n=200) == (0.0, 0.0, 0.0)
    _mean, lo, _hi = M.bootstrap_ci([1.0] * 18 + [0.0] * 2, n=1000)
    assert lo > 0  # ดีขึ้นชัด → CI ไม่คร่อม 0
    with pytest.raises(ValueError):
        M.bootstrap_ci([])


def test_best_threshold_separates():
    floor, bacc = M.best_threshold([0.7, 0.8, 0.65], [0.4, 0.5, 0.45])
    assert bacc == 1.0
    assert 0.5 < floor <= 0.65
    assert M.best_threshold([], [0.1]) == (None, None)


# ---------- runner logic (fake search / fake answers) ----------
def _result(path, text, sim, rank):
    hit = SimpleNamespace(id=f"c{rank}", doc_path=path, title="t", section="s", ord=rank, text=text)
    return SimpleNamespace(hit=hit, score=1 / (60 + rank), vector_rank=rank, fulltext_rank=None, vector_sim=sim)


def test_retrieval_evaluate_question_and_aggregate():
    R = _load("run_retrieval")
    q = {
        "id": "q1", "type": "fact", "split": "dev", "question": "x",
        "gold_paths": ["D:/w/a.md"], "gold_snippets": ["คำตอบที่ถูกต้อง อยู่ตรงนี้"], "answer_keywords": ["k"],
    }
    resp = SimpleNamespace(
        results=[
            _result("D:/w/b.md", "ไม่เกี่ยว", 0.6, 1),
            _result("d:\\w\\A.md", "เกริ่น คำตอบที่ถูกต้อง\nอยู่ตรงนี้ ท้าย", 0.55, 2),
            _result("D:/w/a.md", "อีกชิ้นของไฟล์เดียวกัน", 0.5, 3),
        ],
        timings_ms={"embed": 5},
    )
    rec = R.evaluate_question(q, resp, k=10)
    assert rec["doc_hit@1"] == 0.0 and rec["doc_hit@3"] == 1.0
    assert rec["doc_mrr"] == pytest.approx(0.5)
    assert rec["chunk_mrr"] == pytest.approx(0.5)
    assert rec["max_vector_sim"] == 0.6 and rec["top1_vector_sim"] == 0.6

    neg = {**q, "id": "n1", "type": "negative", "gold_paths": [], "gold_snippets": [], "answer_keywords": []}
    nrec = R.evaluate_question(neg, SimpleNamespace(results=[_result("D:/w/b.md", "t", 0.3, 1)]), k=10)
    assert "doc_mrr" not in nrec and nrec["max_vector_sim"] == 0.3

    for r in (rec, nrec):
        r["mode"], r["wall_ms"] = "hybrid", 1
    summary = R.aggregate([rec, nrec])
    assert summary["hybrid"]["answerable"]["n"] == 1
    assert summary["hybrid"]["fact"]["doc_mrr"] == pytest.approx(0.5)
    assert summary["hybrid"]["_sim"]["best_floor"] == pytest.approx(0.6)
    assert "| hybrid | **answerable** | 1 |" in R.markdown_tables(summary, 10)


def test_retrieval_run_mode_survives_errors():
    R = _load("run_retrieval")
    q = {"id": "q1", "type": "fact", "split": "dev", "question": "x",
         "gold_paths": ["D:/a.md"], "gold_snippets": ["abcdefghijklmnop"], "answer_keywords": ["k"]}

    def boom(query, mode, k):
        raise RuntimeError("seekdb down")

    recs = R.run_mode([q], "vector", 10, boom, progress=False)
    assert recs[0]["error"].startswith("RuntimeError") and recs[0]["doc_mrr"] == 0.0


def test_retrieval_compare_roundtrip(tmp_path):
    R = _load("run_retrieval")

    def rec(qid, mode, mrr):
        return {"id": qid, "mode": mode, "negative": False, "doc_mrr": mrr, "doc_hit@1": float(mrr == 1),
                "doc_hit@5": float(mrr > 0), "chunk_mrr": mrr, "chunk_hit@5": float(mrr > 0)}

    records = [rec(f"q{i}", "vector", 0.5) for i in range(6)] + [rec(f"q{i}", "hybrid", 1.0) for i in range(6)]
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"records": records}), encoding="utf-8")
    out = R.compare(f"{p}:vector", f"{p}:hybrid", n_boot=200)
    assert "vector → hybrid" in out and "+0.500" in out and "ใช่" in out


def test_answers_score_and_aggregate_with_fake_backend():
    A = _load("run_answers")
    qs = [
        {"id": "q1", "type": "fact", "split": "test", "question": "ถาม 1",
         "gold_paths": ["D:/w/a.md"], "gold_snippets": ["ข้อความทองคำยาวพอสมควร"], "answer_keywords": ["118"]},
        {"id": "q2", "type": "negative", "split": "test", "question": "ถาม 2",
         "gold_paths": [], "gold_snippets": [], "answer_keywords": []},
    ]
    answers = {"ถาม 1": "ขนาดกลาง 118 บรรทัด [1]", "ถาม 2": "ไม่พบในคลังข้อมูล"}

    def ask_fn(question, model):
        yield SimpleNamespace(kind="sources", text="", stats={}, sources=[
            {"n": 1, "doc_path": "D:/w/a.md", "section": "", "text": "...ข้อความทองคำยาวพอสมควร...", "score": 0.1}])
        yield SimpleNamespace(kind="text", text=answers[question], sources=[], stats={})
        yield SimpleNamespace(kind="done", text="", sources=[], stats={
            "prompt_tokens": 500, "prompt_tok_s": 100.0, "output_tokens": 20, "output_tok_s": 10.0,
            "load_s": 1.5, "total_s": 4.0, "search_ms": {}})

    recs = A.run_model("m", qs, ask_fn, progress=False)
    r1, r2 = recs
    assert r1["keyword_ok"] and r1["cited"] and not r1["abstained"] and r1["correct"]
    assert r1["retrieval_had_gold"] and r1["retrieval_doc_hit"]
    assert r2["abstained"] and r2["correct"] and r2["retrieval_had_gold"] is None
    s = A.aggregate(recs)["m"]
    assert s["accuracy_answerable"] == 1.0 and s["abstain_correct_negative"] == 1.0
    assert s["citation_rate"] == 1.0 and s["median_total_s"] == 4.0 and s["median_output_tok_s"] == 10.0
    assert "| m |" in A.markdown_tables({"m": s})


def test_answers_error_counts_as_wrong():
    A = _load("run_answers")
    q = {"id": "q1", "type": "fact", "split": "test", "question": "x",
         "gold_paths": ["D:/a.md"], "gold_snippets": ["abcdefghijklmnop"], "answer_keywords": ["k"]}

    def ask_fn(question, model):
        raise TimeoutError("ollama")
        yield  # pragma: no cover

    recs = A.run_model("m", [q], ask_fn, progress=False)
    assert recs[0]["error"].startswith("TimeoutError") and recs[0]["correct"] is False
    assert A.aggregate(recs)["m"]["errors"] == 1


@pytest.mark.skipif(not Path("D:/Project/llm-wiki").is_dir(), reason="ไม่มี corpus llm-wiki บนเครื่องนี้")
def test_questions_file_passes_validator():
    V = _load("validate_questions")
    qs = V.load_questions(EVAL_DIR / "questions.jsonl")
    errors, _warnings, _ = V.validate(qs)
    assert errors == []
    assert len(qs) == 60
