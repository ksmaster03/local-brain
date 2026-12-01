# eval — วัดคุณภาพการค้นและคำตอบของ local-brain

ชุดคำถามทดสอบ + สคริปต์วัดผล ใช้ตัดสินใจเรื่องรุ่น embedding, มิติ, ค่า RRF, similarity floor และรุ่น LLM
ด้วยตัวเลขจริงแทนความรู้สึก corpus คือ โฟลเดอร์โน้ตของคุณ (ตัวอย่าง: `examples/sample-notes`)

| ไฟล์ | หน้าที่ |
|---|---|
| `questions.jsonl` | คำถาม 60 ข้อ (dev 40 / test 20) เขียนหลังอ่านโน้ตจริง |
| `validate_questions.py` | ตรวจชุดคำถาม: id ซ้ำ, gold path มีจริง, gold snippet อยู่ในไฟล์จริง |
| `metrics.py` | ฟังก์ชันวัดผลแบบ pure (ไม่แตะ DB/Ollama) |
| `run_retrieval.py` | วัดการค้น hybrid / vector / fulltext + เทียบสองผลด้วย bootstrap CI |
| `run_answers.py` | วัดคำตอบของ LLM ผ่าน `local_brain.answer.ask` |
| `results/` | ผลแต่ละรอบเป็น JSON (ชื่อไฟล์มี timestamp) |

## ชุดคำถาม

แต่ละบรรทัดของ `questions.jsonl`:

```json
{"id": "q001", "split": "dev", "type": "fact", "question": "...",
 "gold_paths": ["examples/sample-notes/<rel>.md"],
 "gold_snippets": ["ข้อความจริงจากไฟล์ 15-80 ตัวอักษร"],
 "answer_keywords": ["118"]}
```

| type | จำนวน | ทดสอบอะไร |
|---|---:|---|
| fact | 16 | ถามตรง ๆ หาข้อเท็จจริงจุดเดียว |
| paraphrase | 13 | ถามด้วยคำคนละชุดกับโน้ต — จุดอ่อนของ full-text |
| keyword | 9 | พิมพ์สั้น 1–3 คำแบบช่องค้นหา |
| english | 6 | ถามอังกฤษ แต่โน้ตเป็นไทย |
| cross | 6 | คำตอบอยู่สองไฟล์ (gold_paths มีสองไฟล์) |
| negative | 10 | เรื่องใกล้เคียงที่ **ไม่มี** ใน corpus — คำตอบที่ถูกคือ "ไม่พบในคลังข้อมูล" |

- **split**: `dev` ใช้ปรับค่า (ลองกี่รอบก็ได้) · `test` เก็บไว้วัดครั้งสุดท้าย อย่าจูนค่าโดยดู test
- **answer_keywords**: คำที่คำตอบที่ถูกต้องต้องมีครบทุกตัว เขียน `"a|b"` = ตัวไหนก็ได้ (เช่น `"15,000|15000"`)
- ครอบคลุม 39 จาก 40 ไฟล์ใน vault (เว้น `Home.md` ซึ่งเป็นหน้าสารบัญ)

ตรวจชุดคำถามทุกครั้งที่แก้ (`exit 1` ถ้ามี error):

```powershell
$env:PYTHONUTF8='1'; uv run python eval/validate_questions.py
```

ตัวตรวจเช็คว่า gold_snippet เป็น substring ของไฟล์ gold จริงหลัง NFC + ยุบ whitespace,
cross มี snippet จากทุกไฟล์, keyword ต้องมีที่มาในไฟล์ gold และเตือนถ้า keyword อยู่ในคำถามอยู่แล้ว

## 1. วัดการค้น (retrieval)

ต้อง ingest ด้วยรุ่น embedding + มิติที่จะวัดก่อน (คนละรุ่น/มิติ = คนละตาราง) — ถ้าตารางว่างสคริปต์จะหยุดเอง

```powershell
$env:PYTHONUTF8='1'
uv run python eval/run_retrieval.py --embed embeddinggemma --dim 768 --modes hybrid,vector,fulltext --split dev -k 10
# ปรับ fusion
uv run python eval/run_retrieval.py --embed embeddinggemma --dim 768 --modes hybrid --split dev --rrf-k 30 --top-k-vector 40
# ทดสอบ logic โดยไม่แตะ seekdb/Ollama (ผลปลอม)
uv run python eval/run_retrieval.py --dry-run --split all --out-dir $env:TEMP
```

### metric

| metric | ความหมาย |
|---|---|
| doc hit@k | มีผลจาก **ไฟล์** ใน gold_paths อยู่ใน k อันดับแรกไหม (เทียบ path ไม่สนตัวพิมพ์ ใช้ `/`) |
| chunk hit@k | มี **chunk** ที่มี gold_snippet อยู่ใน k อันดับแรกไหม — เข้มกว่า doc-level เพราะต้องได้ท่อนที่มีคำตอบจริง ไม่ใช่แค่ไฟล์ถูก |
| MRR@k | ค่าเฉลี่ยของ 1/อันดับของผลที่ถูกตัวแรก (อันดับ 1 = 1.0, อันดับ 2 = 0.5, ไม่เจอ = 0) |

- ทุกค่าเฉลี่ยเฉพาะคำถามที่มีคำตอบ (ไม่รวม negative) แยกตาม type และรวมเป็นแถว **answerable**
- chunk-level เทียบหลัง NFC + ยุบ whitespace + ตัด `*` และ `` ` `` + ไม่สนตัวพิมพ์ เพื่อไม่ให้ขึ้นกับว่า chunker เก็บ markdown ไว้หรือไม่
- ถ้า chunker ตัดกลาง snippet พอดี chunk-level จะนับว่าพลาดทั้งที่ค้นถูก ให้ดู doc-level ประกอบเสมอ

### similarity floor (ตอบ "ไม่พบ" เมื่อคล้ายน้อยเกินไป)

ตารางที่สองแสดงการกระจาย (min / median / max) ของ **vector similarity สูงสุดใน top-k** ของคำถาม answerable เทียบกับ negative
ถ้าสองกลุ่มแยกกันชัด ใช้ค่ากลางเป็น floor ได้ · คอลัมน์ "floor แนะนำ" คือค่าที่ให้ balanced accuracy สูงสุดบนชุดที่รัน
(เลือกบน dev แล้วยืนยันบน test — ค่าจากชุดเล็กแบบนี้ overfit ง่าย) · fulltext ไม่มี similarity จึงเป็น `-`
ใน JSON มี `top1_vector_sim` (ของอันดับ 1 จริง ซึ่งใน hybrid อาจว่างถ้าอันดับ 1 มาจาก fulltext อย่างเดียว) เก็บไว้ด้วย

### เทียบสอง config

```powershell
# สองไฟล์ (เช่น embeddinggemma 768 vs 256) เทียบทุก mode ที่มีตรงกัน
uv run python eval/run_retrieval.py --compare eval/results/A.json eval/results/B.json
# สอง mode ในไฟล์เดียว
uv run python eval/run_retrieval.py --compare "eval/results/A.json:vector" "eval/results/A.json:hybrid"
```

เทียบแบบ **paired** รายคำถาม: ผลต่าง = B − A แล้ว bootstrap 2,000 รอบ (seed 0) ได้ช่วงความเชื่อมั่น 95%
ถ้าช่วงไม่คร่อม 0 จึงถือว่าต่างจริง — ชุด dev 34 ข้อที่มีคำตอบ ต่างกัน 1–2 ข้อมักยังคร่อม 0 อย่าสรุปจากค่าเฉลี่ยอย่างเดียว
ท้ายตารางบอกว่ากี่ข้อดีขึ้น/แย่ลง และ id ที่แย่ลง เพื่อไปเปิดดูใน JSON

## 2. วัดคำตอบ (LLM)

```powershell
$env:PYTHONUTF8='1'
uv run python eval/run_answers.py --llm qwen3.5:2b --split test
uv run python eval/run_answers.py --llm qwen3.5:2b,qwen3.5:0.8b,qwen3:1.7b --split test
uv run python eval/run_answers.py --llm qwen3.5:2b --split dev --limit 5      # ลองเร็ว ๆ
uv run python eval/run_answers.py --llm fake --split all --dry-run --out-dir $env:TEMP
```

- ใช้ config จาก `config.toml` (embedding, context_chunks, num_ctx) · `--embed/--dim` เมื่อจะใช้ index รุ่นอื่น
- รันทีละรุ่น แล้ว `ollama.unload` หลังจบแต่ละรุ่น ไม่ให้โมเดลกอง RAM (`--no-unload` เพื่อปิด)
- ข้อแรกของแต่ละรุ่นรวมเวลาโหลดโมเดล (`load_s`) — ดู median มากกว่าค่าเฉลี่ย

### การให้คะแนนต่อข้อ

| ฟิลด์ | ความหมาย |
|---|---|
| `keyword_ok` | มี answer_keywords ครบ (ไม่สนตัวพิมพ์, NFC, `a\|b` = ตัวไหนก็ได้) |
| `cited` | มี `[n]` ที่ 1 ≤ n ≤ จำนวน source |
| `abstained` | มีข้อความ "ไม่พบในคลังข้อมูล" |
| `correct` | negative: ถูกเมื่อ abstained · answerable: ถูกเมื่อ keyword_ok และไม่ abstained |
| `retrieval_had_gold` | มี source chunk ที่มี gold_snippet — แยกได้ว่าพลาดเพราะค้นไม่เจอ หรือเพราะ LLM |

### ตารางสรุปต่อรุ่น

- **acc answerable** — % ข้อที่มีคำตอบแล้วตอบถูก
- **abstain ถูก (neg)** — % ข้อ negative ที่ตอบว่าไม่พบ (ไม่แต่งคำตอบเอง)
- **ปฏิเสธผิด** — % ข้อที่มีคำตอบแต่ LLM ตอบว่าไม่พบ
- **cite rate** — % คำตอบ (ที่ไม่ได้ปฏิเสธ) ที่มีเลขอ้างอิงถูกช่วง
- **acc เมื่อมี gold** — ความแม่นเฉพาะข้อที่ retrieval ส่ง chunk ที่ถูกไปให้แล้ว = คุณภาพของ LLM ล้วน ๆ
- **median / p90 s** — เวลารวมต่อข้อจาก Ollama (`total_s`, ถ้าไม่มีใช้เวลาจริง) · **out tok/s** — ความเร็วสร้างคำตอบ

## ข้อควรระวัง

- **การให้คะแนนด้วย keyword เป็นค่าประมาณ** — คำตอบถูกแต่เขียนคนละรูป (เช่น "หนึ่งร้อยสิบแปด" แทน "118",
  ตอบไทยแทนศัพท์อังกฤษ) จะนับว่าผิด และคำตอบที่มีคำครบแต่ใจความผิดก็นับว่าถูก ก่อนสรุปเลือกรุ่นให้เปิด `answer` ใน JSON อ่านจริง
  โดยเฉพาะข้อที่ `retrieval_had_gold = true` แต่ `correct = false`
- คำตอบที่ปฏิเสธต้องมีวลี "ไม่พบในคลังข้อมูล" ตรงตัว ถ้าโมเดลเขียนต่างไป (เช่น "ไม่มีข้อมูล") จะไม่นับว่าปฏิเสธ
- ชุดเล็ก (dev 40 / test 20) — ตัวเลขแกว่งง่าย ใช้ `--compare` ดู CI ก่อนเชื่อว่าต่างจริง
- ผลใน README นี้ไม่มีตัวเลขจากการรันจริง — ดูไฟล์ใน `results/` ของแต่ละรอบ
- สคริปต์เรียก `Store.stats()` ก่อนรันเพื่อตรวจว่าตารางไม่ว่าง ซึ่งจะ `CREATE ... IF NOT EXISTS` schema ถ้ายังไม่มี (ไม่เขียนข้อมูล)
- แก้ไฟล์ใน vault แล้ว snippet อาจหลุด — รัน `validate_questions.py` ใหม่ทุกครั้งหลังแก้โน้ต

## เทสต์

```powershell
$env:PYTHONUTF8='1'; uv run python -m pytest tests/test_eval_metrics.py
```
