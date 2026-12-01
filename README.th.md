# local-brain

[English](README.md) · **ภาษาไทย**

![local-brain: second brain ส่วนตัวที่รันบนเครื่องคุณเอง](docs/local-brain-hero.jpg)

"สมองที่สอง" สำหรับโน้ตของคุณ ทำงานบนเครื่องตัวเองทั้งหมด ถามเป็นภาษาไทยหรืออังกฤษก็ได้ ระบบค้นไฟล์ Markdown, PDF และ Word แบบผสม (ตามความหมาย + คำตรงตัว) ถ้าต้องการสรุป LLM เล็กในเครื่องจะตอบพร้อมเลขอ้างอิง `[n]` ข้อมูลไม่ออกนอกเครื่อง ไม่ต้องมี GPU และทั้งระบบใช้ RAM สูงสุดราว 3 ถึง 3.6 GB

ที่ทำขึ้นเพราะระบบ RAG ทั่วไปจัดการภาษาไทยได้ไม่ดี ภาษาไทยไม่เว้นวรรคระหว่างคำ และฐานข้อมูลที่ใช้ (seekdb) ไม่มีตัวตัดคำไทย ส่วน LLM เล็กส่วนใหญ่ก็มักแต่งคำตอบขึ้นเอง หรือบน CPU ต้องรอ 30 วินาทีกว่าจะขึ้นคำแรก

## ทำอะไรได้

- **ค้นโฟลเดอร์โน้ต** (ใช้กับ Obsidian vault ได้ทันที) ด้วย vector + full-text ที่ตัดคำไทยถูก แล้วรวมผลด้วย weighted RRF
- **สรุปเมื่อกด**: โมเดล 2B อ่านเฉพาะ 3 ชิ้นที่ค้นเจอ อ้างอิงทุกประโยค และตอบว่า "ไม่พบในคลังข้อมูล" เมื่อไม่มีคำตอบ
- **ใช้ได้ 3 ทาง**: หน้าเว็บ, คำสั่ง CLI และ MCP server ให้ Claude Code ค้นโน้ตของคุณได้
- **sync เฉพาะส่วนที่เปลี่ยน**: embed ใหม่เฉพาะไฟล์ที่แก้ ไฟล์ที่ลบจะหายจาก index และมี scheduled task คอยอัปเดตให้

## ภาพหน้าจอ

| ค้นหา (โหมดสว่าง) | สรุปพร้อมอ้างอิง |
|---|---|
| ![search](docs/screenshot-search.png) | ![answer](docs/screenshot-answer.png) |

| โหมดมืด | มือถือ |
|---|---|
| ![dark](docs/screenshot-dark.png) | ![mobile](docs/screenshot-mobile.png) |

ภาพหน้าจอใช้โน้ตกาแฟสมมติที่แนบมาใน `examples/sample-notes/`

## เริ่มใช้งาน (Windows, macOS/Linux ก็ใช้ได้)

ต้องมี Docker Desktop, [Ollama](https://ollama.com) และ [uv](https://docs.astral.sh/uv/)

```powershell
git clone https://github.com/ksmaster03/local-brain
cd local-brain
copy config.example.toml config.toml      # แล้วแก้ [ingest] sources ให้ชี้โฟลเดอร์โน้ตของคุณ
docker compose up -d                      # seekdb ที่ 127.0.0.1:32881 จำกัด RAM 1 GB
ollama pull embeddinggemma
ollama pull qwen3.5:2b
uv sync
$env:PYTHONUTF8='1'
uv run python -m local_brain.cli ingest
uv run python -m local_brain.cli serve    # http://127.0.0.1:8765
```

ลองกับโน้ตตัวอย่างก่อนได้ โดยตั้ง `$env:LOCAL_BRAIN_CONFIG='examples/config.demo.toml'` ก่อนรัน `ingest` และ `serve`

## คำสั่ง

| คำสั่ง | ทำอะไร |
|---|---|
| `local_brain.cli search "คำค้น" [--mode hybrid\|vector\|fulltext]` | ค้นอย่างเดียว ไม่ใช้ LLM ใช้เวลาราว 0.1 ถึง 0.3 วินาที |
| `local_brain.cli ask "คำถาม" [--model ชื่อ]` | ค้นแล้วให้ LLM ในเครื่องสรุปพร้อมอ้างอิง |
| `local_brain.cli ingest [--full]` | ทำ index ไฟล์ใหม่และไฟล์ที่แก้ |
| `local_brain.cli stats` | จำนวนเอกสาร ชิ้นข้อมูล โมเดล และสถานะบริการ |
| `local_brain.cli serve` | หน้าเว็บที่ 127.0.0.1:8765 |
| `local_brain.cli mcp` | MCP server ผ่าน stdio |

ทุกคำสั่งรันในรูปแบบ `uv run python -m local_brain.cli ...`

**Claude Code (MCP):**
```bash
claude mcp add local-brain --scope user -e PYTHONUTF8=1 -- uv run --directory /path/to/local-brain python -m local_brain.mcp_server
```
tools: `search_brain`, `ask_brain`, `brain_stats`, `update_brain`

**sync อัตโนมัติทุก 30 นาที (Windows Task Scheduler):**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\install-sync-task.ps1 -Minutes 30
```

## ทำงานอย่างไร

![architecture](docs/architecture.png)

การตัดสินใจที่ไม่ชัดเจนตั้งแต่แรก:

- **full-text ภาษาไทยโดยที่ฐานข้อมูลไม่มีตัวตัดคำไทย** ระบบตัดคำแต่ละชิ้นด้วย PyThaiNLP (`newmm`) แล้วเก็บแบบคั่นด้วยช่องว่าง จากนั้นให้ seekdb ทำ index ด้วย parser `space` ที่ตั้ง `min_token_size=1` (ค่าตั้งต้นคือ 3 ซึ่งจะทิ้งคำไทยสั้น ๆ โดยไม่แจ้ง) ฝั่งคำค้นใช้ฟังก์ชันตัดคำเดียวกัน
- **full-text ได้น้ำหนักแค่หนึ่งในสี่** ถ้าให้น้ำหนัก RRF เท่ากัน full-text จะดึงหัวข้อที่มีคำตรงกับคำถามแต่ไม่ได้ตอบคำถามขึ้นมาอยู่บน พอให้น้ำหนัก ×0.25 ก็ยังช่วยเรื่องคำค้นสั้นได้เหมือนเดิม และอันดับของชิ้นข้อมูลถูกต้องขึ้น
- **LLM ไม่จำเป็น และโหลดเมื่อเรียกเท่านั้น** การค้นใช้แค่ embedding model ส่วน LLM โหลดตอนกดสรุป และปล่อยออกจาก RAM หลังว่าง 2 นาที ถ้าไม่มีชิ้นไหนใกล้เคียงทางความหมายและ full-text ก็ไม่เจอ ระบบจะตอบว่าไม่พบทันทีโดยไม่โหลด LLM
- **ปิด thinking เสมอ** บน CPU การคิดของ reasoning model ใช้เวลาหลายสิบวินาที โมเดลที่ template ของ Ollama ไม่รับ `think:false` จะได้ `/no_think` ของ Qwen และตัวกรองที่ตัดบล็อก `<think>` ออกจากสตรีม
- **sync แบบปลอดภัย** เทียบไฟล์ด้วย mtime ก่อน แล้วค่อยเทียบ sha256 โฟลเดอร์ที่สแกนไม่ผ่านจะไม่ทำให้เอกสารถูกลบ และรอบไหนจะลบเอกสารเกินครึ่งของโฟลเดอร์ ระบบจะหยุดการลบรอบนั้นไว้
- **เว็บใช้ได้เฉพาะในเครื่อง** ผูกกับ 127.0.0.1 และรับ Host เฉพาะ loopback (กัน DNS rebinding) ปฏิเสธคำขอที่เป็น `Sec-Fetch-Site: cross-site` และใส่ข้อความจากเอกสารลงหน้าเว็บด้วย `textContent` เท่านั้น

## ผลวัด

วัดเมื่อ 1 ธ.ค. 2026 บน CPU ของ laptop (Intel Core Ultra X9 388H รัน Ollama ด้วย CPU อย่างเดียว) ชุดทดสอบคือ wiki ส่วนตัวภาษาไทยและอังกฤษ 40 ไฟล์ (349 ชิ้น) กับคำถาม 60 ข้อที่เขียนเอง แบ่งเป็น dev 40 ข้อและ test 20 ข้อที่ไม่ได้ใช้ตอนจูน ชุดนี้ไม่ได้รวมไว้ใน repo เพราะเป็นโน้ตส่วนตัว รูปแบบดูได้จาก `eval/questions.sample.jsonl` ซึ่งเขียนจากโน้ตตัวอย่าง

![retrieval results](docs/eval-retrieval.png)

**คุณภาพคำตอบ** (ชุด test: มีคำตอบ 16 ข้อ ไม่มีคำตอบ 4 ข้อ ใช้ 3 ชิ้นแรก ตรวจด้วย keyword):

| โมเดล | ตอบถูก (ข้อที่มีคำตอบ) | ตอบ "ไม่พบ" ถูก | อ้างอิง | เวลา median / p90 | RAM สูงสุดทั้งระบบ |
|---|---:|---:|---:|---:|---:|
| **qwen3.5:2b** (ค่าเริ่มต้น) | 88% | 1 จาก 4 | 100% | 7.9 / 10.1 วินาที | 3.08 GiB |
| iapp/chinda-qwen3-4b | 94% | 4 จาก 4 | 100% | 33.1 / 60.0 วินาที | 3.57 GiB |
| qwen3:1.7b | 56% | 3 จาก 4 | 92% | 6.9 / 10.6 วินาที | ไม่ได้วัด |
| qwen3.5:0.8b | 56% | 2 จาก 4 | 100% | 5.6 / 11.2 วินาที | ไม่ได้วัด |

วิธีอ่านคอลัมน์ "ตอบไม่พบถูก": ตรวจโดยดูว่าคำตอบมีข้อความ "ไม่พบในคลังข้อมูล" ตรงตัวหรือไม่ มีคำตอบหนึ่งของ qwen3.5:2b ที่บอกว่าหัวข้อนั้น "ไม่ปรากฏในเอกสาร" ซึ่งความหมายถูก แต่ใช้คำอื่นจึงถูกนับว่าผิด และผลขยับได้ระหว่างรอบ เพราะ Ollama บน CPU ให้ผลไม่ตายตัวแม้ตั้ง temperature เป็น 0 รอบก่อนหน้าในวันเดียวกัน qwen3.5:2b ปฏิเสธถูก 2 จาก 4 และรุ่น 0.8B ถูก 3 จาก 4 ส่วนข้อที่มีคำตอบได้ผลเท่ากันทั้งสองรอบ

ผลวัดอื่น: เทียบ embeddinggemma กับ qwen3-embedding:0.6b บนชุด dev ได้ vector chunk hit@1 เท่ากับ 0.735 และ 0.559 ingest 349 ชิ้นใช้ 67 กับ 256 วินาที และเวลาค้น median 126 กับ 276 ms ส่วน container ของ seekdb ตอนว่างใช้ RAM ราว 110 MiB

รันซ้ำได้ด้วย:
```powershell
uv run python eval/run_retrieval.py --modes hybrid,vector,fulltext --split test
uv run python eval/run_answers.py --llm qwen3.5:2b --split test
uv run python scripts/ram_profile.py "คำถามของคุณ" --model qwen3.5:2b
```

## ข้อจำกัด

- ชุดประเมินคำตอบยังเล็ก (20 ข้อ) และตรวจด้วย keyword ตัวเลขเปอร์เซ็นต์จึงใช้ดูแนวโน้มเท่านั้น
- qwen3.5:2b ยังตอบคำถามที่ไม่มีคำตอบในคลังอยู่บ้าง รอบล่าสุดแต่งคำตอบขึ้นมาเอง 1 ข้อ และตอบยาวโดยไม่ได้ให้คำตอบอีก 1 ข้อ ถ้าคำตอบผิดสร้างความเสียหายมากกว่าความช้า ให้เปลี่ยนเป็น `iapp/chinda-qwen3-4b` ใน `config.toml` (ช้ากว่าราว 3 เท่า)
- PDF ที่เป็นภาพสแกนจะถูกข้าม เพราะยังไม่มี OCR
- ค่า `min_vector_sim = 0.34` จูนไว้สำหรับ embeddinggemma 768 มิติ ถ้าเปลี่ยน embedding model ต้องจูนใหม่
- ผู้พัฒนา seekdb ระบุว่า Docker image ใช้สำหรับทดสอบ แต่สร้าง index ใหม่จากไฟล์ของคุณได้เสมอด้วย `ingest --full`
- ทดสอบบน Windows 11 ซึ่ง embedded mode ของ seekdb ค้าง จึงต้องใช้ server mode ผ่าน Docker

## License

[MIT](LICENSE)
