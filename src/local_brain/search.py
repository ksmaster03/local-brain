"""Hybrid search: full-text (ตัดคำไทย) + vector (HNSW) รวมด้วย Reciprocal Rank Fusion"""

from __future__ import annotations

from dataclasses import dataclass, field

from local_brain import ollama, thai
from local_brain.config import Settings, settings
from local_brain.store import Hit, Store


@dataclass
class Result:
    hit: Hit
    score: float  # คะแนน RRF
    vector_rank: int | None = None
    fulltext_rank: int | None = None
    vector_sim: float | None = None


@dataclass
class SearchResponse:
    query: str
    query_tokens: str
    results: list[Result] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)


def rrf_fuse(
    ranked_lists: list[list[Hit]], k: int, weights: list[float] | None = None
) -> list[tuple[str, float, list[int | None]]]:
    """คืน [(id, rrf_score, [rank ในแต่ละลิสต์ หรือ None])] เรียงคะแนนจากมากไปน้อย (rank เริ่มที่ 1)"""
    weights = weights or [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}
    ranks: dict[str, list[int | None]] = {}
    for li, hits in enumerate(ranked_lists):
        for rank, h in enumerate(hits, start=1):
            scores[h.id] = scores.get(h.id, 0.0) + weights[li] / (k + rank)
            ranks.setdefault(h.id, [None] * len(ranked_lists))[li] = rank
    order = sorted(scores, key=lambda i: scores[i], reverse=True)
    return [(i, scores[i], ranks[i]) for i in order]


def search(
    query: str,
    mode: str = "hybrid",
    k: int | None = None,
    cfg: Settings | None = None,
    store: Store | None = None,
) -> SearchResponse:
    """mode: hybrid | vector | fulltext"""
    import time

    cfg = cfg or settings()
    store = store or Store(cfg)
    k = k or cfg.search.final_k
    s = cfg.search
    resp = SearchResponse(query=query, query_tokens=thai.tokenize_for_query(query))

    vec_hits: list[Hit] = []
    ft_hits: list[Hit] = []
    if mode in ("hybrid", "vector"):
        t = time.perf_counter()
        qv = ollama.embed_query(query, cfg)
        resp.timings_ms["embed"] = round((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        vec_hits = store.search_vector(qv, s.top_k_vector)
        resp.timings_ms["vector"] = round((time.perf_counter() - t) * 1000)
    if mode in ("hybrid", "fulltext"):
        t = time.perf_counter()
        ft_hits = store.search_fulltext(resp.query_tokens, s.top_k_fulltext)
        resp.timings_ms["fulltext"] = round((time.perf_counter() - t) * 1000)

    by_id = {h.id: h for h in [*ft_hits, *vec_hits]}
    sim = {h.id: h.score for h in vec_hits}
    fused = rrf_fuse([vec_hits, ft_hits], s.rrf_k, [1.0, s.fulltext_weight])
    for cid, score, (vr, fr) in fused[:k]:
        resp.results.append(
            Result(hit=by_id[cid], score=score, vector_rank=vr, fulltext_rank=fr, vector_sim=sim.get(cid))
        )
    return resp
