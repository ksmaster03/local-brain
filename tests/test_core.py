"""unit tests ของแกนกลาง (ไม่ต้องมี seekdb/Ollama): RRF, ตัดสินข้าม LLM, ตัดคำไทย, ตรวจ config"""

import random

import pytest

from local_brain import answer, search, thai
from local_brain.config import load
from local_brain.ollama import ThinkFilter
from local_brain.search import Result, rrf_fuse
from local_brain.store import Hit


def hit(i: str, score: float = 0.0) -> Hit:
    return Hit(id=i, doc_path=f"/n/{i}.md", title=i, section="", ord=0, text=f"text {i}", score=score)


# ---------- RRF ----------
def test_rrf_ranks_start_at_one_and_missing_is_none():
    fused = rrf_fuse([[hit("a"), hit("b")], [hit("b"), hit("c")]], k=60)
    ranks = {cid: r for cid, _, r in fused}
    assert ranks["a"] == [1, None]
    assert ranks["b"] == [2, 1]
    assert ranks["c"] == [None, 2]
    assert fused[0][0] == "b"  # อยู่ทั้งสองลิสต์ คะแนนรวมสูงสุด


def test_rrf_weight_zero_ignores_second_list():
    fused = rrf_fuse([[hit("a"), hit("b")], [hit("b"), hit("z")]], k=60, weights=[1.0, 0.0])
    order = [cid for cid, _, _ in fused]
    assert order[:2] == ["a", "b"]
    assert {cid: s for cid, s, _ in fused}["z"] == 0.0


def test_rrf_low_fulltext_weight_keeps_vector_top():
    # vector อันดับ 1 = a, full-text อันดับ 1 = c · น้ำหนัก 0.25 ต้องให้ a ชนะ
    fused = rrf_fuse([[hit("a"), hit("b")], [hit("c"), hit("a")]], k=60, weights=[1.0, 0.25])
    assert fused[0][0] == "a"


def test_search_hybrid_uses_store_and_weights(monkeypatch):
    class FakeStore:
        def search_vector(self, emb, limit):
            return [hit("v1", 0.9), hit("both", 0.8)]

        def search_fulltext(self, toks, limit):
            return [hit("ft1", 3.0), hit("both", 2.0)]

    monkeypatch.setattr(search.ollama, "embed_query", lambda q, cfg: [0.0])
    cfg = load(search={"fulltext_weight": 0.25})
    resp = search.search("กาแฟ", cfg=cfg, store=FakeStore(), k=3)
    ids = [r.hit.id for r in resp.results]
    # both = 1/62 + 0.25/62 > v1 = 1/61 > ft1 = 0.25/61
    assert ids == ["both", "v1", "ft1"]
    both = next(r for r in resp.results if r.hit.id == "both")
    assert (both.vector_rank, both.fulltext_rank, both.vector_sim) == (2, 2, 0.8)


# ---------- ข้าม LLM ----------
def res(sim: float | None, ft_rank: int | None) -> Result:
    return Result(hit=hit("x"), score=0.01, vector_rank=1, fulltext_rank=ft_rank, vector_sim=sim)


@pytest.mark.parametrize(
    ("results", "floor", "skip"),
    [
        ([], 0.34, True),  # ไม่มีผลเลย
        ([res(0.30, None)], 0.34, True),  # ห่างทุกตัวและไม่มี full-text
        ([res(0.30, 1)], 0.34, False),  # cosine ต่ำแต่ full-text เจอ (ชื่อ/รหัสตรง)
        ([res(0.50, None)], 0.34, False),  # เกิน floor
        ([res(0.10, None)], 0.0, False),  # floor ปิด
    ],
)
def test_should_skip_llm(results, floor, skip):
    assert answer.should_skip_llm(results, floor)[0] is skip


def test_ask_skip_sends_empty_sources_and_never_calls_llm(monkeypatch):
    fake = search.SearchResponse(query="q", query_tokens="q", results=[res(0.2, None)])
    monkeypatch.setattr(answer, "search", lambda *a, **k: fake)

    def boom(*a, **k):
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(answer.ollama, "chat_stream", boom)
    events = list(answer.ask("อะไรก็ได้", cfg=load(answer={"min_vector_sim": 0.34})))
    assert [e.kind for e in events] == ["sources", "text", "done"]
    assert events[0].sources == []
    assert events[1].text == answer.NOT_FOUND
    assert events[2].stats["skipped_llm"] is True


def test_build_messages_puts_citation_rule_last():
    msgs = answer.build_messages("ถาม", [res(0.9, 1)])
    assert msgs[0]["role"] == "system"
    assert msgs[1]["content"].rstrip().endswith(f'"{answer.NOT_FOUND}")')
    assert "[1]" in msgs[1]["content"]


# ---------- ตัดคำไทย ----------
def test_tokenize_index_splits_thai_and_lowercases():
    toks = thai.tokenize_for_index("ตั้งค่า SeekDB ให้ค้นคำไทยได้").split()
    assert "seekdb" in toks and "ไทย" in toks and "ตั้งค่า" in toks


def test_tokenize_query_drops_stopwords_but_falls_back_when_empty():
    assert "อะไร" not in thai.tokenize_for_query("กาแฟ คือ อะไร").split()
    assert thai.tokenize_for_query("อะไร") == "อะไร"  # ตัดหมดแล้วว่าง → คืนแบบไม่ตัด


def test_tokenize_same_function_both_sides():
    # ข้อความเดียวกันต้องได้ token ชุดเดียวกัน (ไม่งั้น MATCH AGAINST ไม่แมตช์)
    text = "การชงกาแฟด้วย V60"
    assert set(thai.tokenize_for_query(text).split()) <= set(thai.tokenize_for_index(text).split())


# ---------- config ----------
def test_config_rejects_unsafe_database_name():
    with pytest.raises(ValueError):
        load(seekdb={"database": "x`; DROP DATABASE y; --"})


def test_config_rejects_non_int_dim():
    with pytest.raises(ValueError):
        load(ollama={"embed_dim": "768); DROP TABLE x; --"})


def test_config_rejects_unknown_key():
    with pytest.raises(ValueError):
        load(search={"nope": 1})


def test_table_name_is_sql_safe():
    t = load(ollama={"embed": "Weird/Model:Tag-v1", "embed_dim": 256}).table
    assert t == "chunks_weird_model_tag_v1_256"


# ---------- ThinkFilter fuzz ----------
CASES = [
    ("<think>คิด</think>คำตอบ [1]", "คำตอบ [1]"),
    ("<think>\n\nคำตอบเลย", "คำตอบเลย"),
    ("ก่อน</think>หลัง", "ก่อนหลัง"),  # แท็กปิดลอย
    ("<think>a</think>x<think>b</think>y", "xy"),
    ("ราคา <thin ไม่ใช่แท็ก", "ราคา <thin ไม่ใช่แท็ก"),
]


@pytest.mark.parametrize(("text", "expected"), CASES)
def test_think_filter_any_split(text, expected):
    rng = random.Random(7)
    for _ in range(200):
        cuts = sorted(rng.sample(range(1, len(text)), k=min(len(text) - 1, rng.randint(0, 6))))
        pieces = [text[i:j] for i, j in zip([0, *cuts], [*cuts, len(text)])]
        f = ThinkFilter()
        assert "".join(f.feed(p) for p in pieces) + f.flush() == expected
    f = ThinkFilter()  # ทีละตัวอักษร
    assert "".join(f.feed(ch) for ch in text) + f.flush() == expected
