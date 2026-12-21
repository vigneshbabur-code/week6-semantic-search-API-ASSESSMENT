import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
import pymupdf
import tiktoken
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "docs"
CHUNKS_OUT = ROOT / "data" / "chunks.jsonl"
ID_NS = uuid.UUID("2f1e4d6c-8b9a-4c3d-9e2f-1a0b3c5d7e9f")


def ensure_sample_docs() -> list[Path]:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("leave_policy.pdf", "pdf", "Leave Policy", "Employees get 18 annual leave days. Unused balance up to 5 days carries over. Sick leave requires a note after 3 days."),
        ("security_guide.pdf", "pdf", "Security Guide", "Rotate API keys every 90 days. Enforce MFA on production consoles. Encrypt backups with AES-256."),
        ("incident_sop.pdf", "pdf", "Incident SOP", "Acknowledge P1 alerts in 15 minutes. Open a bridge call immediately. Publish postmortems within 48 hours."),
        ("onboarding.docx", "docx", "Onboarding", "Provision laptop and SSO account on day one. Configure SSH keys for Git repositories."),
        ("runbook.txt", "txt", "Runbook", "Check PgBouncer pool saturation before scaling replicas. Inspect slow queries with EXPLAIN ANALYZE."),
    ]
    out = []
    for name, kind, title, body in specs:
        p = DOCS_DIR / name
        if not p.exists():
            if kind == "pdf":
                doc = pymupdf.open()
                for page_no in range(1, 5):
                    page = doc.new_page()
                    page.insert_text((72, 72), f"{title} - Page {page_no}", fontsize=15)
                    page.insert_text((72, 110), f"{body} Section {page_no} operational notes.", fontsize=11)
                doc.save(str(p))
                doc.close()
            elif kind == "docx":
                d = Document()
                d.add_heading(title, level=1)
                d.add_paragraph(body)
                d.save(str(p))
            else:
                p.write_text(f"# {title}\n{body}\n", encoding="utf-8")
        out.append(p)
    return out


def extract_document(path: Path) -> list[dict]:
    ext = path.suffix.lower()
    created = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
    if ext == ".pdf":
        doc = pymupdf.open(str(path))
        pages = []
        for i, page in enumerate(doc, start=1):
            txt = page.get_text("text").strip()
            heading = txt.splitlines()[0] if txt else f"Page {i}"
            pages.append({"source": path.name, "page": i, "section": heading, "created_date": created, "doc_type": "PDF", "text": txt})
        doc.close()
        return pages
    if ext == ".docx":
        d = Document(str(path))
        txt = "\n".join(p.text.strip() for p in d.paragraphs if p.text.strip())
        return [{"source": path.name, "page": 1, "section": "Document", "created_date": created, "doc_type": "DOCX", "text": txt}]
    txt = path.read_text(encoding="utf-8", errors="replace").strip()
    return [{"source": path.name, "page": 1, "section": "Notes", "created_date": created, "doc_type": "TXT", "text": txt}]


def fixed_token_chunks(text: str, size: int, overlap: int) -> list[str]:
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(tokens), step):
        win = tokens[start : start + size]
        if not win:
            break
        chunks.append(enc.decode(win))
        if start + size >= len(tokens):
            break
    return chunks


def sentence_chunks(text: str, max_tokens: int = 256) -> list[str]:
    enc = tiktoken.get_encoding("cl100k_base")
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    out, cur, cur_tok = [], [], 0
    for s in sents:
        t = len(enc.encode(s))
        if cur and cur_tok + t > max_tokens:
            out.append(" ".join(cur))
            cur, cur_tok = [s], t
        else:
            cur.append(s)
            cur_tok += t
    if cur:
        out.append(" ".join(cur))
    return out


def recursive_chunks(text: str, chunk_size: int = 512, chunk_overlap: int = 50) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_text(text)


def make_chunk_id(source: str, page: int, chunk_index: int) -> str:
    return str(uuid.uuid5(ID_NS, f"{source}:{page}:{chunk_index}"))


def describe_chunk(chunk: dict) -> str:
    return f"{chunk['source']}, page {chunk['page']}, {chunk['section']}"


def build_metadata_chunks(docs_pages: list[dict], chunk_size: int = 256, overlap: int = 32) -> list[dict]:
    records = []
    for rec in docs_pages:
        parts = fixed_token_chunks(rec["text"], size=chunk_size, overlap=overlap)
        for idx, part in enumerate(parts):
            cid = make_chunk_id(rec["source"], rec["page"], idx)
            records.append({
                "id": cid,
                "content_hash": hashlib.sha256(part.encode("utf-8")).hexdigest(),
                "source": rec["source"],
                "page": rec["page"],
                "section": rec["section"],
                "created_date": rec["created_date"],
                "chunk_index": idx,
                "doc_type": rec["doc_type"],
                "text": part,
            })
    return records


def main() -> None:
    files = ensure_sample_docs()
    all_pages = []
    for f in files:
        all_pages.extend(extract_document(f))

    joined = "\n\n".join(p["text"] for p in all_pages)
    f_512 = fixed_token_chunks(joined, 512, 50)
    s_256 = sentence_chunks(joined, 256)
    r_512 = recursive_chunks(joined, 512, 50)
    print(f"Fixed 512/50: {len(f_512)} chunks | Sentence: {len(s_256)} chunks | Recursive 512/50: {len(r_512)} chunks")
    if len(f_512) >= 2:
        print("Split sentence sample:", repr(f_512[0][-60:]), "->", repr(f_512[1][:60]))

    # Chunk-size experiment table (128, 256, 512, 1024)
    q_pairs = [
        ("annual leave days", 1), ("carry over", 1), ("sick leave", 1),
        ("API keys", 2), ("MFA", 2), ("AES-256", 3),
        ("P1 alerts", 4), ("postmortems", 2), ("SSO", 1), ("PgBouncer", 1),
    ]
    print("\n| Chunk Size | Chunks | Hit@3 |")
    print("|---:|---:|:---:|")
    for sz in (128, 256, 512, 1024):
        ov = max(8, sz // 8)
        ch = build_metadata_chunks(all_pages, chunk_size=sz, overlap=ov)
        hits = 0
        for q, expected_page in q_pairs:
            q_terms = set(q.lower().split())
            ranked = sorted(ch, key=lambda c: len(q_terms & set(c["text"].lower().split())), reverse=True)
            if any(c["page"] == expected_page for c in ranked[:3]):
                hits += 1
        print(f"| {sz} | {len(ch)} | {hits}/{len(q_pairs)} |")

    chunks = build_metadata_chunks(all_pages, chunk_size=256, overlap=32)
    with open(CHUNKS_OUT, "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c) + "\n")
    print("Citation sample:", describe_chunk(chunks[0]))

    # Re-index & single-paragraph edit check
    store = {c["id"]: c["content_hash"] for c in chunks}
    run1 = len(store)
    for c in chunks:
        store[c["id"]] = c["content_hash"]
    run2 = len(store)

    edited_pages = [dict(p) for p in all_pages]
    edited_pages[0]["text"] = "Employees get 22 annual leave days after policy update."
    edited_chunks = build_metadata_chunks(edited_pages, chunk_size=256, overlap=32)
    replaced = 0
    for c in edited_chunks:
        if store.get(c["id"]) != c["content_hash"]:
            replaced += 1
            store[c["id"]] = c["content_hash"]
    print(f"Run 1: {run1} points | Run 2: {run2} | Run 3 (1 edit): {len(store)}, {replaced} replaced")


if __name__ == "__main__":
    main()