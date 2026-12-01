"""ตรวจ eval/questions.jsonl: โครงสร้าง, id ซ้ำ, gold path มีจริง, gold_snippet อยู่ในไฟล์จริง (verbatim หลัง NFC+ยุบ whitespace)

รัน:  uv run python eval/validate_questions.py [--questions eval/questions.jsonl] [--corpus D:/Project/llm-wiki]
exit 0 = ผ่าน · exit 1 = มี error
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import metrics

TYPES = ("fact", "paraphrase", "keyword", "english", "cross", "negative")
SPLITS = ("dev", "test")
REQUIRED = {
    "id": str,
    "split": str,
    "type": str,
    "question": str,
    "gold_paths": list,
    "gold_snippets": list,
    "answer_keywords": list,
}
SNIPPET_MIN, SNIPPET_MAX = 15, 80


def load_questions(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if line.strip():
                q = json.loads(line)
                q["_line"] = lineno
                out.append(q)
    return out


def corpus_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*.md") if ".obsidian" not in p.parts and not p.name.startswith(".")
    )


def validate(questions: list[dict]) -> tuple[list[str], list[str], dict[str, str]]:
    """คืน (errors, warnings, cache ของเนื้อไฟล์)"""
    errors: list[str] = []
    warnings: list[str] = []
    texts: dict[str, str] = {}
    seen: set[str] = set()

    def read(p: str) -> str | None:
        if p not in texts:
            fp = Path(p)
            texts[p] = fp.read_text(encoding="utf-8") if fp.is_file() else None
        return texts[p]

    for q in questions:
        tag = f"{q.get('id', '?')} (line {q['_line']})"
        for key, typ in REQUIRED.items():
            if not isinstance(q.get(key), typ):
                errors.append(f"{tag}: field '{key}' ต้องเป็น {typ.__name__}")
        if errors and errors[-1].startswith(tag):
            continue
        if q["id"] in seen:
            errors.append(f"{tag}: id ซ้ำ")
        seen.add(q["id"])
        if q["split"] not in SPLITS:
            errors.append(f"{tag}: split '{q['split']}' ไม่รู้จัก")
        if q["type"] not in TYPES:
            errors.append(f"{tag}: type '{q['type']}' ไม่รู้จัก")
        if not q["question"].strip():
            errors.append(f"{tag}: question ว่าง")

        negative = q["type"] == "negative"
        if negative:
            if q["gold_paths"] or q["gold_snippets"] or q["answer_keywords"]:
                errors.append(f"{tag}: negative ต้องมี gold_paths/gold_snippets/answer_keywords ว่าง")
            continue

        if not q["gold_paths"]:
            errors.append(f"{tag}: ไม่มี gold_paths")
        if not q["gold_snippets"]:
            errors.append(f"{tag}: ไม่มี gold_snippets")
        if not 1 <= len(q["answer_keywords"]) <= 3:
            errors.append(f"{tag}: answer_keywords ต้องมี 1-3 ตัว")
        if q["type"] == "cross" and len(q["gold_paths"]) < 2:
            errors.append(f"{tag}: cross ต้องมี gold_paths ≥ 2")

        gold_texts: dict[str, str] = {}
        for p in q["gold_paths"]:
            if "\\" in p:
                errors.append(f"{tag}: gold path ต้องใช้ forward slash: {p}")
            t = read(metrics.resolve_gold(p))
            if t is None:
                errors.append(f"{tag}: ไม่พบไฟล์ {p}")
            else:
                gold_texts[p] = t

        strict_files = {p: metrics.normalize_strict(t) for p, t in gold_texts.items()}
        covered_paths: set[str] = set()
        nq = metrics.normalize(q["question"])
        for s in q["gold_snippets"]:
            if not SNIPPET_MIN <= len(s) <= SNIPPET_MAX:
                errors.append(f"{tag}: snippet ยาว {len(s)} ตัวอักษร (ต้อง {SNIPPET_MIN}-{SNIPPET_MAX}): {s!r}")
            ns = metrics.normalize_strict(s)
            hits = [p for p, t in strict_files.items() if ns in t]
            if not hits:
                errors.append(f"{tag}: snippet ไม่อยู่ใน gold file ใดเลย: {s!r}")
            covered_paths.update(hits)
            if metrics.normalize(s) in nq:
                errors.append(f"{tag}: question ลอก gold snippet ตรง ๆ: {s!r}")
        if q["type"] == "cross":
            for p in gold_texts:
                if p not in covered_paths:
                    errors.append(f"{tag}: cross แต่ไม่มี snippet ที่มาจาก {p}")

        # keyword ต้องมีที่มาใน gold file (อย่างน้อยหนึ่ง alternative) ไม่งั้นเป็นคำที่ LLM เดาเอา
        loose_all = " ".join(metrics.normalize(t) for t in gold_texts.values())
        for kw in q["answer_keywords"]:
            alts = [metrics.normalize(a) for a in kw.split("|") if a.strip()]
            if not alts:
                errors.append(f"{tag}: answer_keyword ว่าง")
            elif not any(a in loose_all for a in alts):
                errors.append(f"{tag}: answer_keyword {kw!r} ไม่ปรากฏใน gold file")
            elif any(a in nq for a in alts):
                warnings.append(f"{tag}: answer_keyword {kw!r} อยู่ในคำถามแล้ว (ให้คะแนนง่ายเกินจริง)")
    return errors, warnings, texts


def report(questions: list[dict], corpus_root: Path) -> str:
    lines = []
    counts = collections.Counter((q["type"], q["split"]) for q in questions)
    lines.append("| type | dev | test | รวม |")
    lines.append("|---|---:|---:|---:|")
    for t in TYPES:
        d, s = counts[(t, "dev")], counts[(t, "test")]
        lines.append(f"| {t} | {d} | {s} | {d + s} |")
    nd = sum(v for (_, sp), v in counts.items() if sp == "dev")
    nt = sum(v for (_, sp), v in counts.items() if sp == "test")
    lines.append(f"| **รวม** | {nd} | {nt} | {nd + nt} |")

    used = collections.Counter(metrics.norm_path(p) for q in questions for p in q.get("gold_paths", []))
    files = corpus_files(corpus_root) if corpus_root.is_dir() else []
    if files:
        rel = {metrics.norm_path(str(f)): f.relative_to(corpus_root).as_posix() for f in files}
        covered = [r for k, r in rel.items() if k in used]
        missing = [r for k, r in rel.items() if k not in used]
        lines.append("")
        lines.append(f"corpus {len(files)} ไฟล์ · ครอบคลุม {len(covered)} ไฟล์")
        lines.append("ไม่ครอบคลุม: " + (", ".join(missing) if missing else "-"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    ap.add_argument("--corpus", default="examples/sample-notes")
    args = ap.parse_args(argv)

    questions = load_questions(Path(args.questions))
    errors, warnings, _ = validate(questions)
    print(f"คำถาม {len(questions)} ข้อ")
    print(report(questions, Path(args.corpus)))
    for w in warnings:
        print(f"WARN  {w}")
    for e in errors:
        print(f"ERROR {e}")
    print("ผ่าน ✓" if not errors else f"ไม่ผ่าน: {len(errors)} error")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
