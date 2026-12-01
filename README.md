# local-brain

**English** · [ภาษาไทย](README.th.md)

![local-brain: a private second brain running on your own machine](docs/local-brain-hero.jpg)

A private "second brain" for your notes that runs entirely on your own computer. Ask in Thai or English and it searches your Markdown, PDF and Word files with hybrid search (meaning + exact words). If you want a summary, a small local LLM answers with `[n]` citations. Nothing leaves the machine, it needs no GPU, and the whole stack peaks at about 3 to 3.6 GB of RAM.

I built it because the usual RAG stacks handle Thai poorly. Thai has no spaces between words, and the database used here (seekdb) has no Thai tokenizer. Most small LLMs also either make up answers or wait 30 seconds before the first word on a CPU.

## What it does

- **Search** your notes folder (Obsidian vaults work as is) with vector + Thai-aware full-text search, fused with weighted RRF
- **Summarise on demand**: a 2B model reads only the top 3 chunks, cites them, and says "ไม่พบในคลังข้อมูล" (not in the knowledge base) when the answer isn't there
- **Three ways in**: a web page, a CLI, and an MCP server so Claude Code can search your notes
- **Incremental sync**: only changed files are re-embedded. Deleted files leave the index, and a scheduled task keeps it fresh

## Screenshots

| Search (light) | Summary with citations |
|---|---|
| ![search](docs/screenshot-search.png) | ![answer](docs/screenshot-answer.png) |

| Dark mode | Mobile |
|---|---|
| ![dark](docs/screenshot-dark.png) | ![mobile](docs/screenshot-mobile.png) |

The screenshots use the bundled fictional coffee notes in `examples/sample-notes/`.

## Quick start (Windows, also works on macOS/Linux)

You need Docker Desktop, [Ollama](https://ollama.com) and [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/ksmaster03/local-brain
cd local-brain
copy config.example.toml config.toml      # then set [ingest] sources to your notes folder
docker compose up -d                      # seekdb on 127.0.0.1:32881, capped at 1 GB RAM
ollama pull embeddinggemma
ollama pull qwen3.5:2b
uv sync
$env:PYTHONUTF8='1'
uv run python -m local_brain.cli ingest
uv run python -m local_brain.cli serve    # http://127.0.0.1:8765
```

Try it on the sample notes first: `$env:LOCAL_BRAIN_CONFIG='examples/config.demo.toml'` before `ingest` and `serve`.

## Usage

| Command | What it does |
|---|---|
| `local_brain.cli search "query" [--mode hybrid\|vector\|fulltext]` | Search only. No LLM, about 0.1 to 0.3 s |
| `local_brain.cli ask "question" [--model NAME]` | Search, then a cited summary from the local LLM |
| `local_brain.cli ingest [--full]` | Index new and changed files |
| `local_brain.cli stats` | Docs, chunks, models, service health |
| `local_brain.cli serve` | Web UI on 127.0.0.1:8765 |
| `local_brain.cli mcp` | MCP server over stdio |

Run each as `uv run python -m local_brain.cli ...`.

**Claude Code (MCP):**
```bash
claude mcp add local-brain --scope user -e PYTHONUTF8=1 -- uv run --directory /path/to/local-brain python -m local_brain.mcp_server
```
Tools: `search_brain`, `ask_brain`, `brain_stats`, `update_brain`.

**Auto sync every 30 minutes (Windows Task Scheduler):**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\install-sync-task.ps1 -Minutes 30
```

## How it works

![architecture](docs/architecture.png)

Design decisions that weren't obvious:

- **Thai full-text without a Thai tokenizer.** Chunks are tokenised with PyThaiNLP (`newmm`) and stored space-separated. seekdb then indexes them with its `space` parser and `min_token_size=1`. The default of 3 silently drops short Thai words. Queries go through the same function.
- **Full-text gets a quarter of the vote.** With equal RRF weights, full-text pulled up headings that share words with the question but don't answer it. Weighting it ×0.25 kept its help on keyword queries and fixed chunk ranking.
- **The LLM is optional and loaded on demand.** Search needs only the embedding model. The LLM loads when you ask for a summary and unloads after 2 idle minutes. If nothing is semantically close and full-text finds nothing either, the system answers "not found" without loading the LLM.
- **Thinking is always off.** On a CPU, a reasoning model's hidden thinking costs tens of seconds. Models whose Ollama template ignores `think:false` get Qwen's `/no_think` and a stream filter that strips `<think>` blocks.
- **Safe incremental sync.** Files are compared by mtime, then by sha256. A folder that fails to scan never causes deletions, and a run that would delete more than half of a source's documents is held back.
- **Local-only web server.** It binds to 127.0.0.1 with a loopback Host allowlist (DNS rebinding) and rejects `Sec-Fetch-Site: cross-site`. Document text is inserted with `textContent` only.

## Results

Measured on 2026-12-01 on a laptop CPU (Intel Core Ultra X9 388H, CPU-only inference through Ollama). The test set is my own 40-note Thai/English wiki (349 chunks) and 60 hand-written questions split into 40 dev and 20 held-out test. They are not included because they are personal notes. `eval/questions.sample.jsonl` shows the format over the sample notes.

![retrieval results](docs/eval-retrieval.png)

**Answers** (test split: 16 answerable and 4 unanswerable questions, top 3 chunks, keyword-scored):

| Model | Correct (answerable) | Said "not found" on unanswerable | Cited | Median / p90 time | Peak RAM, whole stack |
|---|---:|---:|---:|---:|---:|
| **qwen3.5:2b** (default) | 88% | 1 of 4 | 100% | 7.9 s / 10.1 s | 3.08 GiB |
| iapp/chinda-qwen3-4b | 94% | 4 of 4 | 100% | 33.1 s / 60.0 s | 3.57 GiB |
| qwen3:1.7b | 56% | 3 of 4 | 92% | 6.9 s / 10.6 s | n/a |
| qwen3.5:0.8b | 56% | 2 of 4 | 100% | 5.6 s / 11.2 s | n/a |

How to read the "not found" column: it is scored by an exact match on "ไม่พบในคลังข้อมูล". One qwen3.5:2b answer correctly said the topic "does not appear in the documents" but in other words, so it counted as wrong. Results also move between runs: Ollama on a CPU is not fully deterministic even at temperature 0. In an earlier run on the same day, qwen3.5:2b abstained correctly on 2 of 4 and the 0.8B model on 3 of 4. Accuracy on answerable questions was identical in both runs.

Other measurements: embeddinggemma vs qwen3-embedding:0.6b on the dev split gave vector chunk hit@1 of 0.735 vs 0.559. Ingesting 349 chunks took 67 s vs 256 s, and median search time was 126 ms vs 276 ms. The seekdb container idles at about 110 MiB.

Reproduce:
```powershell
uv run python eval/run_retrieval.py --modes hybrid,vector,fulltext --split test
uv run python eval/run_answers.py --llm qwen3.5:2b --split test
uv run python scripts/ram_profile.py "your question" --model qwen3.5:2b
```

## Known limitations

- The answer evaluation is small (20 questions) and scored by keywords. Treat the percentages as a rough guide.
- qwen3.5:2b still answers some unanswerable questions: in the latest run it made up one answer outright and gave a long non-answer to another. If wrong answers cost you more than speed, switch to `iapp/chinda-qwen3-4b` in `config.toml` (about 3× slower).
- Scanned PDFs are skipped: there is no OCR yet.
- `min_vector_sim = 0.34` was tuned for embeddinggemma (768-d). Re-tune it if you change the embedding model.
- seekdb's Docker image is labelled for testing by its vendor. The index can always be rebuilt from your files with `ingest --full`.
- Tested on Windows 11. seekdb's embedded mode hangs on Windows, so Docker server mode is required there.

## License

[MIT](LICENSE)
