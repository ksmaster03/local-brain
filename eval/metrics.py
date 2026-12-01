"""ฟังก์ชันวัดผล eval แบบ pure (ไม่แตะ DB / Ollama) — ใช้ร่วมกันใน run_retrieval, run_answers, validate และ tests

Normalisation มีสองระดับ:
- normalize_strict(): NFC + ยุบ whitespace — ใช้ตรวจว่า gold_snippet "verbatim" อยู่ในไฟล์จริง (validator)
- normalize():        strict + ตัด markdown emphasis (* และ `) + casefold — ใช้ตอนเทียบกับ chunk ที่ค้นได้
  เพราะ chunker อาจเก็บหรือไม่เก็บ ** / ` ไว้ก็ได้ ตัดทั้งสองฝั่งแล้วผลเหมือนกัน
"""

from __future__ import annotations

import os
import random
import re
import statistics
import unicodedata
from collections.abc import Iterable, Sequence

NOT_FOUND = "ไม่พบในคลังข้อมูล"  # ต้องตรงกับ local_brain.answer.NOT_FOUND (run_answers ตรวจซ้ำตอนรัน)

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
_WS = re.compile(r"\s+")
_MARKUP = dict.fromkeys(map(ord, "*`"), None)
_CITE = re.compile(r"\[(\d+(?:\s*[,،]\s*\d+)*)\]")


# ---------- normalisation ----------
def normalize_strict(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").translate(_ZERO_WIDTH)
    return _WS.sub(" ", text).strip()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").translate(_ZERO_WIDTH).translate(_MARKUP)
    return _WS.sub(" ", text).strip().casefold()


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_gold(path: str) -> str:
    """gold path แบบ relative (เช่น examples/sample-notes/x.md) อิงจาก root ของ repo
    — ให้ชุดคำถามตัวอย่างใช้ได้ทุกเครื่องที่ clone ไป · absolute คงเดิม"""
    p = (path or "").strip().replace("\\", "/")
    if p and not os.path.isabs(p) and not re.match(r"^[A-Za-z]:", p):
        p = os.path.join(REPO_ROOT, p).replace("\\", "/")
    return p


def norm_path(path: str) -> str:
    """เทียบ path แบบไม่สนตัวพิมพ์ ใช้ / เสมอ (Windows) · relative อิง root ของ repo"""
    p = unicodedata.normalize("NFC", resolve_gold(path)).replace("\\", "/")
    p = re.sub(r"/+", "/", p).rstrip("/")
    return p.casefold()


# ---------- relevance ----------
def doc_relevant(doc_path: str, gold_paths: Iterable[str]) -> bool:
    golds = {norm_path(g) for g in gold_paths}
    return norm_path(doc_path) in golds


def chunk_relevant(chunk_text: str, gold_snippets: Iterable[str]) -> bool:
    text = normalize(chunk_text)
    return any(s and normalize(s) in text for s in gold_snippets)


def doc_relevance(doc_paths: Sequence[str], gold_paths: Iterable[str]) -> list[bool]:
    golds = {norm_path(g) for g in gold_paths}
    return [norm_path(p) in golds for p in doc_paths]


def chunk_relevance(chunk_texts: Sequence[str], gold_snippets: Iterable[str]) -> list[bool]:
    snippets = [normalize(s) for s in gold_snippets if s]
    out = []
    for t in chunk_texts:
        nt = normalize(t)
        out.append(any(s in nt for s in snippets))
    return out


# ---------- ranking metrics ----------
def hit_at_k(rels: Sequence[bool], k: int) -> float:
    """1.0 ถ้ามีผลที่เกี่ยวข้องอยู่ใน k อันดับแรก"""
    return 1.0 if any(rels[:k]) else 0.0


def mrr_at_k(rels: Sequence[bool], k: int) -> float:
    """1/อันดับ ของผลเกี่ยวข้องตัวแรกใน k อันดับแรก (ไม่เจอ = 0)"""
    for i, r in enumerate(rels[:k], start=1):
        if r:
            return 1.0 / i
    return 0.0


def first_relevant_rank(rels: Sequence[bool]) -> int | None:
    for i, r in enumerate(rels, start=1):
        if r:
            return i
    return None


# ---------- answer scoring (keyword-based, ประมาณการ) ----------
def keyword_ok(answer: str, keywords: Iterable[str]) -> bool:
    """ทุก keyword ต้องปรากฏ (ไม่สนตัวพิมพ์, NFC) · keyword เขียน "a|b" = ตัวไหนก็ได้"""
    text = normalize(answer)
    for kw in keywords:
        alts = [normalize(a) for a in kw.split("|") if a.strip()]
        if alts and not any(a in text for a in alts):
            return False
    return True


def citations(answer: str) -> list[int]:
    """เลขอ้างอิง [n] / [1, 2] ทั้งหมดในคำตอบ"""
    out: list[int] = []
    for m in _CITE.finditer(answer or ""):
        out.extend(int(x) for x in re.split(r"\s*[,،]\s*", m.group(1)))
    return out


def cited(answer: str, n_sources: int) -> bool:
    """มี [n] อย่างน้อยหนึ่งตัวที่ 1 ≤ n ≤ จำนวน source"""
    return any(1 <= n <= n_sources for n in citations(answer))


def abstained(answer: str) -> bool:
    return normalize(NOT_FOUND) in normalize(answer)


def answer_correct(answer: str, keywords: Sequence[str], negative: bool) -> bool:
    """negative: ถูก = ปฏิเสธว่าไม่พบ · answerable: ถูก = keyword ครบ และไม่ปฏิเสธ"""
    if negative:
        return abstained(answer)
    return keyword_ok(answer, keywords) and not abstained(answer)


# ---------- stats ----------
def mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def percentile(values: Iterable[float | None], q: float) -> float | None:
    """percentile แบบ linear interpolation (q ∈ [0, 100])"""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return float(vals[0])
    pos = (len(vals) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def median(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def distribution(values: Iterable[float | None]) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {"n": len(vals), "min": min(vals), "median": statistics.median(vals), "max": max(vals)}


def bootstrap_ci(
    diffs: Sequence[float], n: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """paired bootstrap ของค่าเฉลี่ยผลต่างรายคำถาม → (mean, lo, hi) ช่วงความเชื่อมั่น 1-alpha

    diffs[i] = metric(config B, คำถาม i) - metric(config A, คำถาม i)
    ถ้า CI ไม่คร่อม 0 ถือว่าต่างกันจริง (ในระดับ alpha)
    """
    d = [float(x) for x in diffs]
    if not d:
        raise ValueError("bootstrap_ci: diffs ว่าง")
    m = sum(d) / len(d)
    rng = random.Random(seed)
    size = len(d)
    means = sorted(sum(d[rng.randrange(size)] for _ in range(size)) / size for _ in range(n))
    lo = percentile(means, 100 * alpha / 2)
    hi = percentile(means, 100 * (1 - alpha / 2))
    return m, lo, hi


def best_threshold(pos: Sequence[float], neg: Sequence[float]) -> tuple[float | None, float | None]:
    """หา similarity floor ที่แยก answerable (pos ควร ≥ floor) กับ negative (ควร < floor) ได้ดีสุด

    คืน (floor, balanced_accuracy) · ข้อมูลไม่พอ → (None, None)
    """
    if not pos or not neg:
        return None, None
    cands = sorted(set(pos) | set(neg))
    best: tuple[float | None, float] = (None, -1.0)
    for t in cands:
        tpr = sum(p >= t for p in pos) / len(pos)
        tnr = sum(x < t for x in neg) / len(neg)
        bacc = (tpr + tnr) / 2
        if bacc > best[1]:
            best = (t, bacc)
    return best[0], best[1]
