# AI Risk Framework RAG Agent

A terminal-based Retrieval-Augmented Generation (RAG) agent for querying AI governance documents — NIST AI RMF and EU AI Act — using NVIDIA NIM embeddings, Pinecone vector search, and Claude Sonnet as the reasoning engine.

---

## Quick Start (one-command)

```bash
# 1. Open the project folder in VS Code
# 2. Drop your PDFs into data/pdfs/
# 3. Ensure .env has real API keys (already present)
# 4. Create venv and install
python -m venv .venv

# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py

# Unix/Mac
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     main.py (single entry point)         │
└────────────┬────────────────────────────────────────────┘
             │
     ┌───────▼────────┐
     │  validate_env  │  Load .env → check NVIDIA / Pinecone / Anthropic keys
     └───────┬────────┘
             │
     ┌───────▼─────────────┐
     │  create_or_connect  │  Pinecone serverless index (cosine, dim=2048)
     │       _index        │
     └───────┬─────────────┘
             │
     ┌───────▼────────┐
     │  ingest_pdfs   │  MD5 dedup → parse → chunk → embed (passage) → upsert
     └───────┬────────┘
             │
     ┌───────▼────────┐        ┌──────────────────────────┐
     │   chat loop    │───────►│  embed query (query mode) │
     └───────┬────────┘        └──────────┬───────────────┘
             │                            │
     ┌───────▼────────┐        ┌──────────▼───────────────┐
     │  query_agent   │◄───────│  retrieve_docs (balanced) │
     └───────┬────────┘        └──────────────────────────┘
             │
     ┌───────▼────────────────────┐
     │  Claude Sonnet (claude-    │  System prompt + context + history
     │  sonnet-4-6)               │
     └───────┬────────────────────┘
             │
     ┌───────▼────────┐
     │ render_response│  rich Markdown rendering
     └────────────────┘
```

---

## Terminal Usage Example

```
╔══════════════════════════════════════════╗
║   AI Risk Framework RAG Agent            ║
║   Knowledge base: NIST AI RMF · EU AI Act║
╠══════════════════════════════════════════╣
║  quit/q/exit → exit                      ║
║  add         → ingest new PDFs           ║
║  table       → example table output      ║
╚══════════════════════════════════════════╝

You: compare NIST and EU AI Act on risk classification

Agent:
| Dimension       | NIST AI RMF              | EU AI Act                     |
|-----------------|--------------------------|-------------------------------|
| Risk tiers      | 4 functions (not tiers)  | Unacceptable / High / Limited |
| Legal binding   | No                       | Yes (EU market)               |
| Enforcement     | None                     | Fines up to 6% global revenue |
| Scope           | Federal + voluntary       | All AI in EU market           |
| Documentation   | AI RMF Playbook          | Conformity assessment         |
```

---

## Features

- **MD5 deduplication** — PDFs already embedded are skipped on re-run
- **Source-balanced retrieval** — fetches top chunks per source, preventing one large document from dominating results
- **Asymmetric embeddings** — passages embedded with `input_type=passage`, queries with `input_type=query` (NVIDIA NIM best practice)
- **Conversational history** — full multi-turn context passed to Claude on every query
- **Rich terminal rendering** — Markdown tables, headers, and code blocks rendered natively in the terminal
- **Single entry point** — everything in `main.py`, no framework overhead

---

## Project Structure

```
runpoint_INTVW2/
├── .claude/
│   └── settings.json          # auto-accept edits
├── .env                       # API keys (never committed)
├── .gitignore
├── main.py                    # entire agent
├── requirements.txt
├── README.md
├── CLAUDE.md
├── data/
│   ├── pdfs/                  # drop PDFs here (not committed)
│   ├── parsed/                # extracted text (not committed)
│   └── embeddings.json        # MD5 tracker (not committed)
├── scripts/
│   ├── activate.sh
│   ├── run.sh
│   └── deactivate.sh
└── .github/
    └── workflows/
        ├── ci.yml
        └── lint.yml
```

---

## Environment Variables

| Variable            | Purpose                        |
|---------------------|--------------------------------|
| `NVIDIA_API_KEY`    | NVIDIA NIM embeddings API      |
| `PINECONE_API_KEY`  | Pinecone vector database       |
| `ANTHROPIC_API_KEY` | Claude Sonnet completions      |

---

## Dependencies

| Package                    | Purpose                        |
|----------------------------|--------------------------------|
| `anthropic`                | Claude Sonnet API client       |
| `httpx`                    | NVIDIA NIM HTTP requests       |
| `langchain-text-splitters` | Recursive text chunking        |
| `pinecone`                 | Vector store client            |
| `pypdf`                    | PDF text extraction            |
| `python-dotenv`            | `.env` loading                 |
| `rich`                     | Terminal Markdown rendering    |

---

## Cost Estimates

| Operation              | Approx. Cost           |
|------------------------|------------------------|
| Embed 100-page PDF     | ~$0.01 (NVIDIA NIM)    |
| Pinecone serverless    | ~$0.10/1M reads        |
| Claude Sonnet query    | ~$0.003–$0.015/query   |
| Typical session (10q)  | < $0.20 total          |

---

## Troubleshooting

| Problem                          | Root Cause                             | Fix                                           |
|----------------------------------|----------------------------------------|-----------------------------------------------|
| `Missing API keys` on startup    | .env missing or has placeholder values | Edit `.env`, set real keys                    |
| `NVIDIA embed API error 401`     | Invalid NVIDIA key                     | Verify key at build.nvidia.com                |
| `Index not found` after creation | Pinecone index still initializing      | Wait 30s and re-run                           |
| PDF produces empty pages         | Scanned/image-only PDF                 | Use OCR tool first (e.g. Adobe Acrobat)       |
| Rich Markdown not rendering      | Windows terminal without UTF-8         | Set `PYTHONIOENCODING=utf-8` or use VS Code   |
| Embeddings slow / timeout        | Large batch or slow network            | Reduce `EMBED_BATCH_SIZE` in constants        |
| Stale embeddings after PDF edit  | Old MD5 in tracker                     | Delete `data/embeddings.json` and re-run      |

---

## Note: Local-First Design

The GitHub repo exists for version control and backup only. The agent runs entirely from this local folder. You never need to clone from GitHub to use it — just open the folder in VS Code and run `python main.py`.
