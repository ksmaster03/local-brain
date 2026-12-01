"""ตัดคำไทยสำหรับ full-text ของ seekdb (ซึ่งไม่มีตัวตัดคำไทย)

PyThaiNLP newmm → คั่นด้วยช่องว่าง → parser `space` ของ seekdb
(วัดแล้วดีกว่า parser ngram ทั้ง hit@1 และความแม่นของวลี)
ที่ตั้ง min_token_size=1 · ต้องใช้ฟังก์ชันเดียวกันทั้งตอน ingest และตอน query ไม่งั้นไม่แมตช์
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from pythainlp.tokenize import word_tokenize

_PURE_PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)

# คำเชื่อม/คำเติมที่ดึงผลไม่เกี่ยวมาเวลาอยู่ใน query (ตัดเฉพาะฝั่ง query ไม่ตัดตอน index)
_QUERY_STOPWORDS = frozenset(
    ["ที่", "และ", "หรือ", "ของ", "ใน", "การ", "ความ", "ได้", "ให้", "ไป", "มา", "ว่า", "จะ", "ก็", "ไม่", "มี", "เป็น", "อยู่", "คือ", "กับ", "แล้ว", "อะไร", "ยังไง", "อย่างไร", "ไหม", "มั้ย", "หรือไม่", "บ้าง", "ครับ", "ค่ะ", "คะ", "นะ", "หน่อย", "ช่วย", "บอก", "อธิบาย", "the", "a", "an", "of", "to", "in", "is", "are", "what", "how", "does", "do"]
)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text)


@lru_cache(maxsize=4096)
def _tokens(text: str) -> tuple[str, ...]:
    out: list[str] = []
    for tok in word_tokenize(normalize(text), engine="newmm", keep_whitespace=False):
        tok = tok.strip().lower()
        if tok and not _PURE_PUNCT_RE.match(tok):
            out.append(tok)
    return tuple(out)


def tokenize_for_index(text: str) -> str:
    """ข้อความ → token คั่นช่องว่าง สำหรับคอลัมน์ text_tokens"""
    return " ".join(_tokens(text))


def tokenize_for_query(text: str) -> str:
    """เหมือน tokenize_for_index แต่ตัด stopword ทิ้ง · ถ้าตัดแล้วว่างให้คืนแบบไม่ตัด"""
    toks = _tokens(text)
    kept = [t for t in toks if t not in _QUERY_STOPWORDS]
    return " ".join(kept or toks)
