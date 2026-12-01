"""วัด RAM รวมของ local-brain ขณะทำงานจริง: seekdb container + โมเดลที่ Ollama โหลด + โปรเซส Python

รัน: uv run python scripts/ram_profile.py "คำถาม" [--model qwen3.5:2b]
นับเฉพาะโมเดลของ local-brain (embedding + LLM ใน config) — โมเดลของงานอื่นที่ค้างใน Ollama ไม่นับ
"""

from __future__ import annotations

import argparse
import subprocess
import threading
import time

import httpx
import psutil

from local_brain.answer import ask
from local_brain.config import settings


def seekdb_mib() -> float:
    out = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", "local-brain-seekdb"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    val = out.split("/")[0].strip()
    num = float("".join(ch for ch in val if ch.isdigit() or ch == "."))
    return num * (1024 if "GiB" in val else 1)


def models_mib(names: set[str]) -> float:
    r = httpx.get(f"{settings().ollama.url}/api/ps", timeout=10).json()
    return sum(m["size"] for m in r.get("models", []) if m["name"] in names or m["model"] in names) / 2**20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--model")
    a = ap.parse_args()
    cfg = settings()
    llm = a.model or cfg.ollama.llm
    names = {llm, f"{llm}:latest", cfg.ollama.embed, f"{cfg.ollama.embed}:latest"}
    proc = psutil.Process()
    peak = {"models": 0.0, "py": 0.0, "seekdb": 0.0}
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            peak["models"] = max(peak["models"], models_mib(names))
            peak["py"] = max(peak["py"], proc.memory_info().rss / 2**20)
            time.sleep(0.3)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    peak["seekdb"] = seekdb_mib()
    t0 = time.perf_counter()
    answer = ""
    for ev in ask(a.question, cfg, model=llm):
        if ev.kind == "text":
            answer += ev.text
    elapsed = time.perf_counter() - t0
    peak["seekdb"] = max(peak["seekdb"], seekdb_mib())
    stop.set()
    th.join()
    total = sum(peak.values())
    print(f"answer ({elapsed:.1f}s): {answer.strip()[:200]}")
    print(
        f"peak MiB — ollama models {peak['models']:.0f} · seekdb {peak['seekdb']:.0f} · "
        f"python {peak['py']:.0f} · รวม {total:.0f} MiB ({total / 1024:.2f} GiB)"
    )


if __name__ == "__main__":
    main()
