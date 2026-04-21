from __future__ import annotations
import hashlib, io, json, os, sys, time
from pathlib import Path
from typing import Any
import httpx
from anthropic import Anthropic
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader
from rich.console import Console
from rich.table import Table
from rich import box
from rich.markdown import Markdown
from rich.panel import Panel

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
console = Console()

# ── Constants ────────────────────────────────────────────────────────────────
PDF_DIR            = Path("data/pdfs")
PARSED_DIR         = Path("data/parsed")
EMBEDDINGS_TRACKER = Path("data/embeddings.json")

NVIDIA_EMBED_URL   = "https://integrate.api.nvidia.com/v1/embeddings"
NVIDIA_EMBED_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2"
EMBED_DIM          = 2048
EMBED_BATCH_SIZE   = 128
EMBED_TIMEOUT      = 60

PINECONE_INDEX  = "nist-gdpr-aicomp"
PINECONE_CLOUD  = "aws"
PINECONE_REGION = "us-east-1"

TOP_K         = 5
PER_SOURCE    = 5
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 100

CLAUDE_MODEL = "claude-sonnet-4-6"


# ── Environment ──────────────────────────────────────────────────────────────
def validate_env() -> dict[str, str]:
    load_dotenv()
    required = ["NVIDIA_API_KEY", "PINECONE_API_KEY", "ANTHROPIC_API_KEY"]
    env: dict[str, str] = {}
    missing = []
    for key in required:
        val = os.getenv(key, "").strip()
        if not val or "YOUR_KEY_HERE" in val:
            missing.append(key)
        else:
            env[key] = val
    if missing:
        console.print(f"[bold red]Missing or placeholder API keys: {', '.join(missing)}[/bold red]")
        console.print("Edit .env and set real values, then re-run.")
        sys.exit(1)
    return env


# ── File utilities ───────────────────────────────────────────────────────────
def get_file_hash(path: Path) -> str:
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            md5.update(chunk)
    return md5.hexdigest()


def load_embeddings_tracker() -> dict[str, str]:
    if EMBEDDINGS_TRACKER.exists():
        return json.loads(EMBEDDINGS_TRACKER.read_text(encoding="utf-8"))
    return {}


def save_embeddings_tracker(tracker: dict[str, str]) -> None:
    EMBEDDINGS_TRACKER.write_text(
        json.dumps(tracker, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# ── PDF parsing ──────────────────────────────────────────────────────────────
def parse_pdf(pdf_path: Path) -> list[str]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)
    return pages


def save_parsed_output(pdf_name: str, pages: list[str]) -> None:
    sep = "\n" + "=" * 60 + "\n"
    out = sep.join(pages)
    dest = PARSED_DIR / (Path(pdf_name).stem + ".txt")
    dest.write_text(out, encoding="utf-8")


# ── Chunking ─────────────────────────────────────────────────────────────────
def chunk_text(pages: list[str], source_name: str) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    full_text = "\n".join(pages)
    chunks = splitter.split_text(full_text)
    return [
        {"text": c, "source": source_name, "chunk_id": i}
        for i, c in enumerate(chunks)
    ]


# ── Embeddings ───────────────────────────────────────────────────────────────
def embed_texts(
    texts: list[str], api_key: str, input_type: str = "passage"
) -> list[list[float]]:
    all_embeddings: list[list[float]] = []
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        console.print(
            f"  Embedding batch {i // EMBED_BATCH_SIZE + 1}"
            f"/{(len(texts) - 1) // EMBED_BATCH_SIZE + 1} ..."
        )
        payload = {
            "model": NVIDIA_EMBED_MODEL,
            "input": batch,
            "input_type": input_type,
            "encoding_format": "float",
        }
        resp = httpx.post(
            NVIDIA_EMBED_URL, json=payload, headers=headers, timeout=EMBED_TIMEOUT
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"NVIDIA embed API error {resp.status_code}: {resp.text[:400]}"
            )
        data = resp.json()
        all_embeddings.extend(item["embedding"] for item in data["data"])
    return all_embeddings


class Embeddings:
    def __init__(self, api_key: str) -> None:
        self._key = api_key

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return embed_texts(texts, self._key, input_type="passage")

    def embed_query(self, text: str) -> list[float]:
        return embed_texts([text], self._key, input_type="query")[0]


# ── Pinecone ─────────────────────────────────────────────────────────────────
def create_or_connect_index(api_key: str) -> Any:
    pc = Pinecone(api_key=api_key)
    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX not in existing:
        console.print(f"Creating Pinecone index [cyan]{PINECONE_INDEX}[/cyan] ...")
        pc.create_index(
            name=PINECONE_INDEX,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        # Poll until ready
        while True:
            status = pc.describe_index(PINECONE_INDEX).status
            if status.get("ready"):
                break
            console.print("  Waiting for index to be ready ...")
            time.sleep(3)
        console.print("[green]Index ready.[/green]")
    else:
        console.print(f"Connected to existing index [cyan]{PINECONE_INDEX}[/cyan].")
    return pc.Index(PINECONE_INDEX)


# ── Ingestion ────────────────────────────────────────────────────────────────
def ingest_pdfs(env: dict[str, str], index: Any) -> None:
    tracker = load_embeddings_tracker()
    embedder = Embeddings(env["NVIDIA_API_KEY"])
    pdfs = list(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        console.print("[yellow]No PDFs found in data/pdfs/ — skipping ingestion.[/yellow]")
        return

    for pdf_path in pdfs:
        file_hash = get_file_hash(pdf_path)
        if tracker.get(pdf_path.name) == file_hash:
            console.print(f"[dim]Skipping {pdf_path.name} (unchanged)[/dim]")
            continue

        console.print(f"\n[bold]Ingesting:[/bold] {pdf_path.name}")
        pages = parse_pdf(pdf_path)
        console.print(f"  Parsed {len(pages)} pages")
        save_parsed_output(pdf_path.name, pages)

        chunks = chunk_text(pages, pdf_path.name)
        console.print(f"  Split into {len(chunks)} chunks")

        texts = [c["text"] for c in chunks]
        embeddings = embedder.embed_documents(texts)

        vectors = [
            {
                "id": f"{pdf_path.stem}_chunk_{c['chunk_id']}",
                "values": emb,
                "metadata": {"source": c["source"], "text": c["text"], "chunk_id": c["chunk_id"]},
            }
            for c, emb in zip(chunks, embeddings)
        ]

        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            index.upsert(vectors=vectors[i : i + batch_size])

        tracker[pdf_path.name] = file_hash
        save_embeddings_tracker(tracker)
        console.print(f"[green]  Done — {len(vectors)} vectors upserted.[/green]")


# ── Retrieval ────────────────────────────────────────────────────────────────
def retrieve_docs(query: str, env: dict[str, str], index: Any) -> list[str]:
    tracker = load_embeddings_tracker()
    embedder = Embeddings(env["NVIDIA_API_KEY"])
    query_vec = embedder.embed_query(query)

    sources = list({name for name in tracker})
    seen_ids: set[str] = set()
    results: list[str] = []

    if sources:
        for source in sources:
            resp = index.query(
                vector=query_vec,
                top_k=PER_SOURCE,
                filter={"source": {"$eq": source}},
                include_metadata=True,
            )
            for match in resp.get("matches", []):
                if match["id"] not in seen_ids:
                    seen_ids.add(match["id"])
                    text = match["metadata"].get("text", "")
                    src = match["metadata"].get("source", source)
                    results.append(f"[Source: {src}]\n{text}")
    else:
        # No tracker yet — global query
        resp = index.query(
            vector=query_vec,
            top_k=TOP_K,
            include_metadata=True,
        )
        for match in resp.get("matches", []):
            if match["id"] not in seen_ids:
                seen_ids.add(match["id"])
                text = match["metadata"].get("text", "")
                src = match["metadata"].get("source", "unknown")
                results.append(f"[Source: {src}]\n{text}")

    return results


# ── Response rendering ───────────────────────────────────────────────────────
def render_response(text: str) -> None:
    console.print(Markdown(text))


# ── Agent query ──────────────────────────────────────────────────────────────
def query_agent(
    user_query: str,
    env: dict[str, str],
    index: Any,
    history: list[dict],
) -> str:
    docs = retrieve_docs(user_query, env, index)
    context = "\n\n---\n\n".join(docs) if docs else "No relevant context found."

    system_prompt = f"""You are an expert analyst on AI governance frameworks, specializing in NIST AI RMF and the EU AI Act.

RESPONSE RULES:
1. Answer directly from the retrieved context. Do not hedge with "the context is limited" or tell the user to read the full documents.
2. If the context contains nothing relevant, say so in one sentence.
3. When the user asks for a comparison, table, or diagram, ALWAYS produce one using Markdown table syntax. Example:

| Framework | Requirement | Enforcement |
|-----------|-------------|-------------|
| EU AI Act | Mandatory   | Legal       |
| NIST RMF  | Voluntary   | None        |

4. For process flows or architecture, use ASCII box diagrams within a fenced code block.
5. Keep prose tight — lead with the direct answer, support with evidence from context, no trailing summaries or caveats.

Retrieved context:
{context}"""

    client = Anthropic(api_key=env["ANTHROPIC_API_KEY"])
    messages = history + [{"role": "user", "content": user_query}]
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2048,
        system=system_prompt,
        messages=messages,
    )
    return response.content[0].text


# ── Banner ───────────────────────────────────────────────────────────────────
def print_banner() -> None:
    banner = (
        "AI Risk Framework RAG Agent\n"
        "Knowledge base: NIST AI RMF · EU AI Act\n\n"
        "[dim]quit/q/exit[/dim] → exit\n"
        "[dim]add[/dim]         → ingest new PDFs\n"
        "[dim]table[/dim]       → example table output"
    )
    console.print(Panel(banner, border_style="cyan", expand=False))


EXAMPLE_TABLE = """
| Framework  | Requirement | Enforcement | Scope            |
|------------|-------------|-------------|------------------|
| EU AI Act  | Mandatory   | Legal/Fine  | EU market        |
| NIST AI RMF| Voluntary   | None        | US federal/wider |
| ISO 42001  | Voluntary   | Cert-based  | Global           |
"""


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    env = validate_env()
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    PARSED_DIR.mkdir(parents=True, exist_ok=True)

    console.print("\n[bold cyan]Connecting to Pinecone ...[/bold cyan]")
    index = create_or_connect_index(env["PINECONE_API_KEY"])

    console.print("\n[bold cyan]Checking for new PDFs to ingest ...[/bold cyan]")
    ingest_pdfs(env, index)

    print_banner()

    history: list[dict] = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "q", "exit"}:
            console.print("[dim]Goodbye.[/dim]")
            break

        if user_input.lower() == "add":
            console.print("[bold cyan]Re-scanning for new PDFs ...[/bold cyan]")
            ingest_pdfs(env, index)
            continue

        if user_input.lower() == "table":
            render_response(EXAMPLE_TABLE)
            continue

        console.print("[dim]Thinking ...[/dim]")
        try:
            answer = query_agent(user_input, env, index, history)
        except Exception as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            continue

        console.print("\n[bold green]Agent:[/bold green]")
        render_response(answer)

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
