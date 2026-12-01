"""seekdb (OceanBase, MySQL protocol) ผ่าน pymysql — server mode ใน Docker

syntax ที่ใช้ ตรวจกับ seekdb (image oceanbase/seekdb) จริงแล้ว:
- `VECTOR(n)` ใส่ค่าเป็น JSON array string
- `CREATE FULLTEXT INDEX .. WITH PARSER space PARSER_PROPERTIES=(min_token_size=1)`
  (default min_token_size=3 ทิ้งคำไทยสั้นเงียบ ๆ)
- `CREATE VECTOR INDEX .. WITH (distance=cosine, type=hnsw)` · ค้นด้วย `ORDER BY cosine_distance(..) APPROXIMATE LIMIT n`

กับดักที่เจอจากการใช้งานจริง:
- seekdb ตัด connection ที่ว่างเกิน wait_timeout → เปิด connection ใหม่ทุกครั้งที่ใช้ (local, ต้นทุนต่ำ)
- DELETE ทีละหลายพันแถวเกิน timeout → ลบเป็นชุด ๆ ละ 500
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import pymysql
from pymysql.connections import Connection

from local_brain.config import Settings, settings

DELETE_BATCH = 500


class SeekDBUnavailable(RuntimeError):
    pass


@dataclass
class Chunk:
    """หนึ่ง chunk ที่จะเขียนลงตาราง (id = sha1(doc_path + ord) ทำโดยฝั่ง ingest)"""

    id: str
    doc_path: str
    title: str
    section: str
    ord: int
    text: str
    text_tokens: str
    embedding: list[float]


@dataclass
class Hit:
    id: str
    doc_path: str
    title: str
    section: str
    ord: int
    text: str
    score: float


@dataclass
class DocRecord:
    path: str
    hash: str
    mtime: float
    n_chunks: int


def _connect(cfg: Settings, database: str | None = None) -> Connection:
    s = cfg.seekdb
    try:
        return pymysql.connect(
            host=s.host,
            port=s.port,
            user=s.user,
            password=s.password,
            database=database,
            connect_timeout=5,
            read_timeout=60,
            write_timeout=60,
            autocommit=False,
            charset="utf8mb4",
        )
    except pymysql.err.OperationalError as exc:
        raise SeekDBUnavailable(
            f"ต่อ seekdb ที่ {s.host}:{s.port} ไม่ได้ ({exc}) — เปิด Docker Desktop แล้ว `docker compose up -d`"
        ) from exc


# schema ที่ตรวจ/สร้างแล้วในโปรเซสนี้ — กัน DDL วิ่งทุกครั้งที่ค้นหรือถาม (Store ถูกสร้างใหม่บ่อย)
_SCHEMA_READY: set[tuple] = set()


class Store:
    def __init__(self, cfg: Settings | None = None):
        self.cfg = cfg or settings()
        self.table = self.cfg.table
        s = self.cfg.seekdb
        self._key = (s.host, s.port, s.database, self.table)

    @property
    def _ready(self) -> bool:
        return self._key in _SCHEMA_READY

    @_ready.setter
    def _ready(self, value: bool) -> None:
        if value:
            _SCHEMA_READY.add(self._key)
        else:
            _SCHEMA_READY.discard(self._key)

    # ---------- connection / schema ----------
    @contextmanager
    def conn(self) -> Iterator[Connection]:
        if not self._ready:
            self.ensure_schema()
        c = _connect(self.cfg, self.cfg.seekdb.database)
        try:
            yield c
        finally:
            c.close()

    def ping(self) -> bool:
        try:
            c = _connect(self.cfg)
        except SeekDBUnavailable:
            return False
        try:
            with c.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() == (1,)
        finally:
            c.close()

    def ensure_schema(self) -> None:
        db = self.cfg.seekdb.database
        dim = self.cfg.ollama.embed_dim
        c = _connect(self.cfg)
        try:
            with c.cursor() as cur:
                cur.execute(f"CREATE DATABASE IF NOT EXISTS `{db}` CHARACTER SET utf8mb4")
                c.select_db(db)
                # docs: สถานะ ingest แบบ incremental แยกตามตาราง chunk (รุ่น embedding)
                cur.execute(
                    """CREATE TABLE IF NOT EXISTS docs (
                        tbl VARCHAR(64) NOT NULL,
                        path VARCHAR(1024) NOT NULL,
                        hash CHAR(64) NOT NULL,
                        mtime DOUBLE NOT NULL,
                        n_chunks INT NOT NULL,
                        ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (tbl, path)
                    )"""
                )
                cur.execute(
                    f"""CREATE TABLE IF NOT EXISTS `{self.table}` (
                        id VARCHAR(64) PRIMARY KEY,
                        doc_path VARCHAR(1024) NOT NULL,
                        title VARCHAR(512) NOT NULL,
                        section VARCHAR(512) NOT NULL,
                        ord_ INT NOT NULL,
                        text LONGTEXT NOT NULL,
                        text_tokens LONGTEXT NOT NULL,
                        embedding VECTOR({dim}) NOT NULL,
                        INDEX idx_doc (doc_path)
                    )"""
                )
                if not self._has_index(cur, "ft_text_tokens"):
                    cur.execute(
                        f"CREATE FULLTEXT INDEX ft_text_tokens ON `{self.table}` (text_tokens) "
                        "WITH PARSER space PARSER_PROPERTIES=(min_token_size=1)"
                    )
                if not self._has_index(cur, "vidx_embedding"):
                    cur.execute(
                        f"CREATE VECTOR INDEX vidx_embedding ON `{self.table}` (embedding) "
                        "WITH (distance=cosine, type=hnsw)"
                    )
            c.commit()
        finally:
            c.close()
        self._ready = True

    def _has_index(self, cur, name: str) -> bool:
        cur.execute(
            """SELECT COUNT(*) FROM information_schema.STATISTICS
               WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = %s AND INDEX_NAME = %s""",
            (self.table, name),
        )
        row = cur.fetchone()
        return bool(row and row[0])

    # ---------- docs (incremental state) ----------
    def list_docs(self) -> dict[str, DocRecord]:
        with self.conn() as c, c.cursor() as cur:
            cur.execute("SELECT path, hash, mtime, n_chunks FROM docs WHERE tbl = %s", (self.table,))
            return {r[0]: DocRecord(r[0], r[1], float(r[2]), int(r[3])) for r in cur.fetchall()}

    def replace_doc(self, path: str, doc_hash: str, mtime: float, chunks: list[Chunk]) -> int:
        """ลบ chunk เดิมของเอกสารแล้วใส่ใหม่ + อัปเดตแถว docs (idempotent)"""
        with self.conn() as c:
            with c.cursor() as cur:
                self._delete_chunks(cur, c, path)
                if chunks:
                    cur.executemany(
                        f"""INSERT INTO `{self.table}`
                            (id, doc_path, title, section, ord_, text, text_tokens, embedding)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                        [
                            (
                                ch.id,
                                ch.doc_path,
                                ch.title[:512],
                                ch.section[:512],
                                ch.ord,
                                ch.text,
                                ch.text_tokens,
                                json.dumps(ch.embedding),
                            )
                            for ch in chunks
                        ],
                    )
                cur.execute(
                    """REPLACE INTO docs (tbl, path, hash, mtime, n_chunks)
                       VALUES (%s,%s,%s,%s,%s)""",
                    (self.table, path, doc_hash, mtime, len(chunks)),
                )
            c.commit()
        return len(chunks)

    def delete_doc(self, path: str) -> None:
        with self.conn() as c:
            with c.cursor() as cur:
                self._delete_chunks(cur, c, path)
                cur.execute("DELETE FROM docs WHERE tbl = %s AND path = %s", (self.table, path))
            c.commit()

    def _delete_chunks(self, cur, c: Connection, path: str) -> None:
        cur.execute(f"SELECT id FROM `{self.table}` WHERE doc_path = %s", (path,))
        ids = [r[0] for r in cur.fetchall()]
        for i in range(0, len(ids), DELETE_BATCH):
            batch = ids[i : i + DELETE_BATCH]
            ph = ",".join(["%s"] * len(batch))
            cur.execute(f"DELETE FROM `{self.table}` WHERE id IN ({ph})", batch)

    def stats(self) -> dict:
        with self.conn() as c, c.cursor() as cur:
            cur.execute(f"SELECT COUNT(*), COUNT(DISTINCT doc_path) FROM `{self.table}`")
            n_chunks, n_docs = cur.fetchone()
            return {"table": self.table, "chunks": int(n_chunks), "docs": int(n_docs)}

    # ---------- search ----------
    def search_fulltext(self, query_tokens: str, limit: int) -> list[Hit]:
        if not query_tokens.strip():
            return []
        with self.conn() as c, c.cursor() as cur:
            cur.execute(
                f"""SELECT id, doc_path, title, section, ord_, text,
                           MATCH(text_tokens) AGAINST(%s IN NATURAL LANGUAGE MODE) AS score
                    FROM `{self.table}`
                    WHERE MATCH(text_tokens) AGAINST(%s IN NATURAL LANGUAGE MODE)
                    ORDER BY score DESC
                    LIMIT %s""",
                (query_tokens, query_tokens, limit),
            )
            return [_hit(r) for r in cur.fetchall()]

    def search_vector(self, embedding: list[float], limit: int) -> list[Hit]:
        with self.conn() as c, c.cursor() as cur:
            cur.execute(
                f"""SELECT id, doc_path, title, section, ord_, text,
                           cosine_distance(embedding, %s) AS dist
                    FROM `{self.table}`
                    ORDER BY dist APPROXIMATE
                    LIMIT %s""",
                (json.dumps(embedding), limit),
            )
            return [_hit(r, distance=True) for r in cur.fetchall()]

    def get_chunks(self, ids: list[str]) -> list[Hit]:
        if not ids:
            return []
        ph = ",".join(["%s"] * len(ids))
        with self.conn() as c, c.cursor() as cur:
            cur.execute(
                f"SELECT id, doc_path, title, section, ord_, text, 0 FROM `{self.table}` WHERE id IN ({ph})",
                ids,
            )
            by_id = {r[0]: _hit(r) for r in cur.fetchall()}
        return [by_id[i] for i in ids if i in by_id]


def _hit(r: tuple, distance: bool = False) -> Hit:
    score = float(r[6])
    return Hit(
        id=r[0],
        doc_path=r[1],
        title=r[2],
        section=r[3],
        ord=int(r[4]),
        text=r[5],
        score=1.0 - score if distance else score,
    )
