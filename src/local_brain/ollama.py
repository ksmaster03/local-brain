"""เรียก Ollama: embedding + chat (LLM โหลดเมื่อเรียก ปล่อยหลัง keep_alive เพื่อประหยัด RAM)"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator

import httpx

from local_brain.config import Settings, settings

EMBED_BATCH = 16


class OllamaError(RuntimeError):
    pass


def _client(cfg: Settings) -> httpx.Client:
    return httpx.Client(base_url=cfg.ollama.url, timeout=httpx.Timeout(600, connect=5))


# ---------- embedding ----------
# แต่ละรุ่นฝึกมากับ prompt คนละแบบ — ใส่ผิดคุณภาพตกเงียบ ๆ
def _doc_prompt(model: str, text: str, title: str) -> str:
    m = model.lower()
    if "embeddinggemma" in m:
        return f"title: {title or 'none'} | text: {text}"
    if "e5" in m:
        return f"passage: {text}"
    return text  # qwen3-embedding, bge-m3: เอกสารไม่ต้องมีคำนำหน้า


def _query_prompt(model: str, query: str) -> str:
    m = model.lower()
    if "embeddinggemma" in m:
        return f"task: search result | query: {query}"
    if "qwen3-embedding" in m:
        return (
            "Instruct: Given a question, retrieve passages from a personal knowledge base "
            f"that answer it\nQuery: {query}"
        )
    if "e5" in m:
        return f"query: {query}"
    return query


def _fit(vec: list[float], dim: int) -> list[float]:
    """ตัดมิติแบบ Matryoshka (EmbeddingGemma/Qwen3 รองรับ) แล้ว L2-normalize ใหม่"""
    if len(vec) < dim:
        raise OllamaError(f"โมเดลคืนเวกเตอร์ {len(vec)} มิติ แต่ config ตั้ง embed_dim={dim}")
    v = vec[:dim]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _embed_raw(cfg: Settings, inputs: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    with _client(cfg) as c:
        for i in range(0, len(inputs), EMBED_BATCH):
            r = c.post(
                "/api/embed",
                json={
                    "model": cfg.ollama.embed,
                    "input": inputs[i : i + EMBED_BATCH],
                    "keep_alive": cfg.ollama.embed_keep_alive,
                    "truncate": True,
                },
            )
            if r.status_code != 200:
                raise OllamaError(f"embed {cfg.ollama.embed}: {r.status_code} {r.text[:300]}")
            out.extend(r.json()["embeddings"])
    return [_fit(v, cfg.ollama.embed_dim) for v in out]


def embed_documents(texts: list[str], titles: list[str], cfg: Settings | None = None) -> list[list[float]]:
    cfg = cfg or settings()
    return _embed_raw(cfg, [_doc_prompt(cfg.ollama.embed, t, ti) for t, ti in zip(texts, titles)])


def embed_query(query: str, cfg: Settings | None = None) -> list[float]:
    cfg = cfg or settings()
    return _embed_raw(cfg, [_query_prompt(cfg.ollama.embed, query)])[0]


# ---------- chat ----------
# รุ่นที่ template ใน Ollama ไม่รู้จัก think:false (เช่น Chinda ใช้ template แบบ .Prompt)
# ต้องปิด thinking ด้วย soft switch "/no_think" ของ Qwen3 ต่อท้ายข้อความผู้ใช้แทน
NO_THINK_SUFFIX_MODELS = ("chinda",)


class ThinkFilter:
    """ตัดบล็อก <think>…</think> ออกจาก stream · ถ้าเปิด <think> แล้วไม่ปิดเลย ถือว่าที่เหลือคือคำตอบ"""

    def __init__(self) -> None:
        self.buf = ""
        self.inside = False
        self.started = False

    def feed(self, piece: str) -> str:
        self.buf += piece
        out = ""
        while True:
            if not self.inside:
                i = self.buf.find("<think>")
                k = self.buf.find("</think>")
                if k != -1 and (i == -1 or k < i):
                    # แท็กปิดลอย ๆ (ไม่มีแท็กเปิด) — ตัดทิ้ง ไม่ให้หลุดไปถึงผู้ใช้
                    out += self.buf[:k]
                    self.buf = self.buf[k + len("</think>") :]
                    continue
                if i == -1:
                    # เก็บท้ายไว้เผื่อแท็กถูกตัดกลางชิ้น ("</think>" ยาวสุด 8 ตัว)
                    keep = max(0, len(self.buf) - len("</think>"))
                    out, self.buf = out + self.buf[:keep], self.buf[keep:]
                    break
                out += self.buf[:i]
                self.buf, self.inside = self.buf[i + len("<think>") :], True
            else:
                j = self.buf.find("</think>")
                if j == -1:
                    break
                self.buf, self.inside = self.buf[j + len("</think>") :], False
        return self._lstrip(out)

    def flush(self) -> str:
        rest, self.buf = self.buf, ""
        return self._lstrip(rest.replace("</think>", ""))

    def _lstrip(self, s: str) -> str:
        if not self.started:
            s = s.lstrip()
            self.started = bool(s)
        return s


def chat_stream(
    messages: list[dict],
    cfg: Settings | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
) -> Iterator[dict]:
    """stream ข้อความทีละชิ้น: yield {"text": ...} และชิ้นสุดท้าย {"done": True, "stats": {...}}

    ปิด thinking เสมอ (บน CPU คิดยาว = รอนาน) · รุ่นที่ไม่รองรับ think จะลองใหม่โดยไม่ส่งพารามิเตอร์นี้
    """
    cfg = cfg or settings()
    model = model or cfg.ollama.llm
    if any(tag in model.lower() for tag in NO_THINK_SUFFIX_MODELS) and messages:
        messages = [*messages[:-1], {**messages[-1], "content": messages[-1]["content"] + " /no_think"}]
    think = ThinkFilter()
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "think": False,
        "keep_alive": cfg.ollama.llm_keep_alive,
        "options": {
            "num_ctx": cfg.ollama.num_ctx,
            "temperature": 0,
            "num_predict": max_tokens or cfg.answer.max_answer_tokens,
        },
    }
    with _client(cfg) as c:
        for attempt in (1, 2):
            with c.stream("POST", "/api/chat", json=body) as r:
                if r.status_code != 200:
                    err = r.read().decode("utf-8", "replace")
                    if attempt == 1 and "think" in err.lower():
                        body.pop("think")
                        continue
                    raise OllamaError(f"chat {body['model']}: {r.status_code} {err[:300]}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    msg = json.loads(line)
                    if msg.get("error"):
                        raise OllamaError(msg["error"])
                    piece = think.feed((msg.get("message") or {}).get("content") or "")
                    if piece:
                        yield {"text": piece}
                    if msg.get("done"):
                        tail = think.flush()
                        if tail:
                            yield {"text": tail}
                        yield {"done": True, "stats": _stats(msg)}
                        return
            # สตรีมจบโดยไม่มี done (connection หลุด/Ollama ปิดกลางทาง) — ปิดงานให้ผู้เรียกไม่ค้าง
            tail = think.flush()
            if tail:
                yield {"text": tail}
            yield {"done": True, "stats": {"incomplete": True}}
            return


def _stats(msg: dict) -> dict:
    ns = 1e9
    pe, pd = msg.get("prompt_eval_count", 0), msg.get("prompt_eval_duration", 0)
    ec, ed = msg.get("eval_count", 0), msg.get("eval_duration", 0)
    return {
        "prompt_tokens": pe,
        "prompt_tok_s": round(pe / (pd / ns), 1) if pd else None,
        "output_tokens": ec,
        "output_tok_s": round(ec / (ed / ns), 1) if ed else None,
        "load_s": round(msg.get("load_duration", 0) / ns, 2),
        "total_s": round(msg.get("total_duration", 0) / ns, 2),
    }


def unload(model: str, cfg: Settings | None = None) -> None:
    """ปล่อยโมเดลออกจาก RAM ทันที (ใช้ใน benchmark)"""
    cfg = cfg or settings()
    with _client(cfg) as c:
        c.post("/api/generate", json={"model": model, "keep_alive": 0})
