# CLAUDE.md — AI Risk Framework RAG Agent

## MVP Status & Design Rationale

Single-file design (`main.py`, ~300 lines). No LangChain orchestration, no abstractions beyond what the task requires. Every operation — parse, chunk, embed, upsert, retrieve, generate — is a plain function. This makes the agent easy to inspect, modify, and debug without navigating multiple layers.

---

## Architecture Flow

```
.env → validate_env()
     → create_or_connect_index()   # Pinecone serverless, cosine, dim=2048
     → ingest_pdfs()               # MD5 dedup → parse → chunk → embed → upsert
     → chat loop
         → query_agent()
             → retrieve_docs()     # source-balanced, asymmetric embed
             → Claude Sonnet       # system prompt + context + history
         → render_response()       # rich Markdown
```

---

## UTF-8 Strategy

Windows terminals default to cp1252. At import time:

```python
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
```

This prevents `UnicodeEncodeError` on rich Markdown output (bullets, em-dashes, table borders) without requiring the user to set environment variables.

---

## MD5 Deduplication

`data/embeddings.json` maps `{filename: md5_hex}`. On each run:
1. Hash the PDF file (64 KB chunks)
2. Compare to stored hash
3. Skip if match — no re-embedding, no re-upserting
4. Update tracker only after successful upsert

Deleting `data/embeddings.json` forces a full re-ingest.

---

## Asymmetric Embeddings

NVIDIA `llama-nemotron-embed-vl-1b-v2` uses asymmetric embedding:
- Documents ingested with `input_type="passage"`
- Queries embedded with `input_type="query"`

Using the wrong type degrades retrieval quality significantly. The `Embeddings` class enforces this separation — `embed_documents` always uses passage mode, `embed_query` always uses query mode.

---

## Source-Balanced Retrieval

`retrieve_docs()` queries Pinecone once per source in the tracker (filtered by `source` metadata field), fetching `PER_SOURCE=5` chunks each. Results are merged and deduplicated by vector ID.

This prevents the largest document from dominating the context window. Without it, a 400-page GDPR document would crowd out a 50-page NIST playbook entirely.

---

## Rich Rendering Strategy

`render_response()` calls `console.print(Markdown(text))`. Rich handles:
- Markdown tables → box-drawn terminal tables
- `**bold**` → bold terminal text
- Fenced code blocks → syntax-highlighted panels
- Headers → colored/styled text

No custom rendering logic needed. Claude's Markdown output maps directly to rich's renderer.

---

## Common Workflows

```bash
# Start the agent (Windows)
.venv\Scripts\python.exe main.py

# Start the agent (Unix/Mac)
.venv/bin/python main.py

# Add a new PDF
# Drop the file into data/pdfs/, then at the prompt type:
add

# Force re-ingest all PDFs
rm data/embeddings.json
python main.py

# Inspect parsed text
cat data/parsed/nist_ai-rmf.txt | head -100

# Reset Pinecone index (from Python)
from pinecone import Pinecone
pc = Pinecone(api_key="...")
pc.delete_index("nist-gdpr-aicomp")
```

---

## Troubleshooting

| Symptom                        | Root Cause                        | Fix                                     |
|--------------------------------|-----------------------------------|-----------------------------------------|
| Agent exits on startup         | Missing/placeholder API key       | Edit `.env`                             |
| NVIDIA 401 error               | Invalid NVIDIA key                | Rotate key at build.nvidia.com          |
| Pinecone 404 on query          | Index deleted externally          | Re-run; `create_or_connect_index` recreates |
| Empty context in answers       | PDFs not in `data/pdfs/`          | Check path, run `add`                   |
| Slow embedding                 | Large PDF, small batch size       | Increase `EMBED_BATCH_SIZE` up to 128   |
| Stale answers after PDF update | Old hash in embeddings tracker    | Delete `data/embeddings.json`           |

---

## Post-MVP Enhancement Ideas

- **Streaming** — `client.messages.stream()` for token-by-token output
- **Reranking** — Pinecone rerank after retrieval for precision
- **Citation links** — return page numbers alongside chunks
- **Web UI** — Streamlit wrapper around `query_agent()`
- **Multi-index** — separate indexes per document corpus
- **Batch ingestion** — parallel PDF processing for large collections
- **Prompt caching** — cache the system prompt with Anthropic's cache headers

---

## Local-First Design

GitHub is used only for version control and backup. The agent is never cloned from or dependent on the remote repo to run. All state lives locally: `.env`, `data/pdfs/`, `data/embeddings.json`. The Pinecone index is the only cloud-side state.
