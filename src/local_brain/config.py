"""โหลด config.toml → dataclass Settings (ค่า default อยู่ที่นี่ ไฟล์ toml override ได้บางส่วน)."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path

# abspath ไม่ใช่ resolve(): ไม่ตาม junction/symlink ให้ path ตรงกับที่ผู้ใช้เห็น (เหมือน ingest.doc_path)
PROJECT_ROOT = Path(os.path.abspath(__file__)).parents[2]


@dataclass(frozen=True)
class SeekDB:
    host: str = "127.0.0.1"
    port: int = 32881
    user: str = "root"
    password: str = ""
    database: str = "local_brain"


@dataclass(frozen=True)
class Ollama:
    url: str = "http://127.0.0.1:11434"
    llm: str = "qwen3.5:2b"
    llm_keep_alive: str = "2m"
    num_ctx: int = 2048
    embed: str = "embeddinggemma"
    embed_dim: int = 768
    embed_keep_alive: str = "10m"


@dataclass(frozen=True)
class Ingest:
    sources: list[str] = field(default_factory=lambda: ["examples/sample-notes"])
    extensions: list[str] = field(default_factory=lambda: [".md", ".txt", ".pdf", ".docx"])
    exclude_dirs: list[str] = field(
        default_factory=lambda: [".git", ".obsidian", "node_modules", ".venv", "__pycache__"]
    )
    chunk_chars: int = 800
    min_chunk_chars: int = 80


@dataclass(frozen=True)
class Search:
    top_k_vector: int = 20
    top_k_fulltext: int = 20
    rrf_k: int = 60
    # น้ำหนัก RRF ฝั่ง full-text (vector = 1.0) — full-text ดึงหัวข้อที่มีคำตรงแต่ไม่ใช่ย่อหน้าที่ตอบ
    fulltext_weight: float = 0.25
    final_k: int = 5


@dataclass(frozen=True)
class Answer:
    context_chunks: int = 3
    max_answer_tokens: int = 512
    # ถ้า vector similarity สูงสุดใน top-k ต่ำกว่านี้ → ตอบ "ไม่พบ" ทันทีโดยไม่โหลด LLM (0 = ปิด)
    min_vector_sim: float = 0.34


_DB_NAME_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")


def _validate(s: Settings) -> None:
    """ค่าที่ถูกนำไปประกอบ SQL (ชื่อฐาน, มิติเวกเตอร์) ต้องผ่านการตรวจก่อน — ค่าอื่นใช้ placeholder"""
    if not _DB_NAME_RE.match(s.seekdb.database):
        raise ValueError(f"seekdb.database ต้องเป็น A-Z a-z 0-9 _ เท่านั้น: {s.seekdb.database!r}")
    dim = s.ollama.embed_dim
    if not isinstance(dim, int) or isinstance(dim, bool) or not 8 <= dim <= 8192:
        raise ValueError(f"ollama.embed_dim ต้องเป็นจำนวนเต็ม 8..8192: {dim!r}")


@dataclass(frozen=True)
class Settings:
    seekdb: SeekDB = field(default_factory=SeekDB)
    ollama: Ollama = field(default_factory=Ollama)
    ingest: Ingest = field(default_factory=Ingest)
    search: Search = field(default_factory=Search)
    answer: Answer = field(default_factory=Answer)

    @property
    def table(self) -> str:
        """ชื่อตาราง chunk ผูกกับรุ่น embedding + มิติ — เปลี่ยนโมเดลแล้วได้ตารางใหม่ ไม่ปนเวกเตอร์คนละสเปซ"""
        slug = re.sub(r"[^a-z0-9]+", "_", self.ollama.embed.lower()).strip("_")
        return f"chunks_{slug}_{self.ollama.embed_dim}"[:64]


def _build(cls, data: dict | None):
    data = data or {}
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"config [{cls.__name__.lower()}] มีคีย์ที่ไม่รู้จัก: {sorted(unknown)}")
    return cls(**data)


def load(path: str | os.PathLike | None = None, **overrides: dict) -> Settings:
    """โหลด settings · overrides เช่น load(ollama={"embed": "x"}) ใช้ใน eval เพื่อสลับโมเดล"""
    cfg_path = Path(path or os.environ.get("LOCAL_BRAIN_CONFIG") or PROJECT_ROOT / "config.toml")
    raw: dict = {}
    if cfg_path.exists():
        with cfg_path.open("rb") as fh:
            raw = tomllib.load(fh)
    for section, values in overrides.items():
        raw.setdefault(section, {}).update(values)
    s = Settings(
        seekdb=_build(SeekDB, raw.get("seekdb")),
        ollama=_build(Ollama, raw.get("ollama")),
        ingest=_build(Ingest, raw.get("ingest")),
        search=_build(Search, raw.get("search")),
        answer=_build(Answer, raw.get("answer")),
    )
    _validate(s)
    return s


@lru_cache(maxsize=1)
def settings() -> Settings:
    return load()
