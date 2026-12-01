"""Phase 0 smoke: schema + full-text ไทย + vector search บน seekdb จริง (ไม่ใช้ Ollama, ใช้เวกเตอร์ปลอม)"""

import random
import sys

from local_brain import thai
from local_brain.config import load
from local_brain.store import Chunk, Store

cfg = load(ollama={"embed": "smoke-test", "embed_dim": 8}, seekdb={"database": "local_brain_smoke"})
st = Store(cfg)
print("ping:", st.ping())
st.ensure_schema()
print("table:", st.table)

texts = [
    "การตั้งค่า seekdb ต้องตั้ง min_token_size เป็น 1 เพื่อให้คำไทยสั้นถูกจัดทำดัชนี",
    "Claude Code ใช้ hook แบบ PreToolUse เพื่อตรวจคำสั่งก่อนรัน",
    "แมวชอบนอนบนโซฟาตอนบ่าย",
]
rng = random.Random(1)
vecs = [[rng.uniform(-1, 1) for _ in range(8)] for _ in texts]
chunks = [
    Chunk(f"smoke-{i}", "smoke.md", "smoke", "", i, t, thai.tokenize_for_index(t), v)
    for i, (t, v) in enumerate(zip(texts, vecs))
]
st.replace_doc("smoke.md", "x" * 64, 0.0, chunks)
print("stats:", st.stats())
print("tokens[0]:", chunks[0].text_tokens)

ok = True
for q in ["ตั้งค่า seekdb", "คำไทย", "แมว", "hook"]:
    qt = thai.tokenize_for_query(q)
    hits = st.search_fulltext(qt, 3)
    print(f"FT {q!r} -> {qt!r}:", [(h.id, round(h.score, 3)) for h in hits])
    ok &= bool(hits)
hits = st.search_vector(vecs[2], 3)
print("VEC near smoke-2:", [(h.id, round(h.score, 3)) for h in hits])
ok &= bool(hits) and hits[0].id == "smoke-2"

st.delete_doc("smoke.md")
print("after delete:", st.stats())
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
