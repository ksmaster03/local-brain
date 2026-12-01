"""ingest คลังตาม config ด้วย embedding หลายรุ่น (คนละตาราง) เพื่อใช้เทียบใน eval

รัน: uv run python scripts/ingest_models.py embeddinggemma:768 qwen3-embedding:0.6b:1024
"""

import sys

from local_brain import ingest
from local_brain.config import load

for spec in sys.argv[1:] or ["embeddinggemma:768"]:
    model, dim = spec.rsplit(":", 1)
    cfg = load(ollama={"embed": model, "embed_dim": int(dim)})
    print(f"== {model} dim={dim} table={cfg.table}", flush=True)
    rep = ingest.run(cfg, on_progress=lambda s: print("  ", s, flush=True))
    print("  report:", rep, flush=True)
