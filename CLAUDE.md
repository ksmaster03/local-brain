# local-brain — กติกาสำหรับทุก session และ subagent

ระบบค้นคลังเอกสารส่วนตัวแบบ local: seekdb (Docker) = hybrid index · Ollama = embedding + LLM เล็ก
เป้าหมายทรัพยากร: **ทั้งระบบใช้ RAM ไม่เกิน 8 GB** (รวม seekdb ~1 GB, embedding, LLM ที่โหลดเฉพาะตอนสรุป)
ผู้ใช้สื่อสารภาษาไทย · comment เชิงธุรกิจเป็นไทย เชิงเทคนิคเป็นอังกฤษได้

## โครงสร้าง
```
config.toml                 ค่าตั้ง (default อยู่ใน src/local_brain/config.py)
docker-compose.yml          seekdb 127.0.0.1:32881 (mem_limit 1g)
src/local_brain/
  config.py   load()/settings() → Settings; Settings.table = ชื่อตาราง chunk ตามรุ่น embedding+มิติ
  thai.py     tokenize_for_index()/tokenize_for_query() — PyThaiNLP newmm (seekdb ไม่มีตัวตัดคำไทย)
  store.py    Store: ensure_schema, list_docs, replace_doc(path, hash, mtime, chunks), delete_doc,
              stats, search_fulltext, search_vector, get_chunks · dataclass Chunk / Hit / DocRecord
  ollama.py   embed_documents(texts, titles), embed_query(q), chat_stream(messages) , unload(model)
  search.py   search(query, mode="hybrid|vector|fulltext", k) → SearchResponse (RRF fusion)
  answer.py   ask(question) → stream AnswerEvent(kind=sources|text|done)
  ingest.py   run(cfg, full=False, on_progress=None) → IngestReport        [ingest agent]
  chunking.py / loaders.py                                                    [ingest agent]
  cli.py      `local-brain ingest|search|ask|stats|serve|mcp`                 [interfaces agent]
  web/        FastAPI + หน้าเว็บเดียว                                         [interfaces agent]
  mcp_server.py  MCP tools ให้ Claude Code ค้นได้                             [interfaces agent]
eval/          ชุดคำถาม + run_eval.py                                          [eval agent]
scripts/       smoke / benchmark
tests/         pytest
```

## สัญญาระหว่างโมดูล (ห้ามเปลี่ยน signature โดยไม่บอก main session)
- `ingest.run(cfg: Settings | None = None, full: bool = False, on_progress: Callable[[str], None] | None = None) -> IngestReport`
  `IngestReport` (dataclass): `scanned, added, updated, unchanged, deleted, failed: int`, `chunks_written: int`,
  `errors: list[tuple[str, str]]`, `seconds: float`
- chunk id = `sha1(f"{doc_path}#{ord}")` hex · `doc_path` = absolute path แบบ forward slash
- `Chunk.title` = ชื่อเอกสาร (H1 หรือชื่อไฟล์) · `Chunk.section` = เส้นทางหัวข้อ เช่น `"บทนำ › ติดตั้ง"`

## วิธีรัน (Windows)
- `$env:PYTHONUTF8='1'; uv run python -m pytest` · สคริปต์: `uv run python scripts/x.py`
  **ใช้ `uv run python -m <tool>` เสมอ** — Smart App Control บล็อก `.venv\Scripts\*.exe`
- seekdb: `docker compose up -d` ในโฟลเดอร์นี้ · port 32881 · root รหัสว่าง
- **เทสต์ที่แตะ seekdb ต้องใช้ database `local_brain_test`** (`load(seekdb={"database": "local_brain_test"})`) ห้ามแตะ `local_brain`
- Ollama ที่ 127.0.0.1:11434 · โมเดล: embeddinggemma, qwen3-embedding:0.6b, qwen3.5:2b, qwen3.5:0.8b, qwen3:1.7b, iapp/chinda-qwen3-4b

## ห้าม
- ห้าม `git add -A` / `git add .` · ห้าม commit/push (main session ทำเมื่อผู้ใช้สั่ง)
- ห้ามแตะ container/โปรเจกต์อื่นบนเครื่อง (แตะได้เฉพาะ `local-brain-seekdb`) · ห้าม `taskkill` แบบเหมา · ห้าม `docker compose down -v`
- ห้ามติดตั้ง dependency เพิ่มเอง — ขอ main session (`uv add` แก้ pyproject/uv.lock ร่วมกัน)
- ห้ามเขียนตัวเลขผลทดสอบที่ไม่ได้รันจริงลงเอกสาร
- ข้อความไทยในไฟล์: เขียน UTF-8 เสมอ · หน้าเว็บใช้ฟอนต์ที่มีตัวไทย (Sarabun/Noto Sans Thai/Leelawadee UI/Tahoma) · ห้าม letter-spacing บนข้อความไทย · ห้าม monospace กับข้อความไทย
