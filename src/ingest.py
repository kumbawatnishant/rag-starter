"""Ingest documents into a FAISS vector index.

Pipeline: load .txt/.pdf from data/raw -> chunk -> embed (MiniLM, CPU) -> save.
Run:  python src/ingest.py
"""
import argparse
import json
import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

BASE = Path(__file__).resolve().parent.parent
RAW_DIR = BASE / "data" / "raw"
PROC_DIR = BASE / "data" / "processed"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # ~90MB, CPU-fast


PDF_ENCODING_FIXES = {
    'K®ß√a': 'Krishna', 'På√∂u': 'Pandu', 'Bhîma': 'Bhima',
    'Yudhiß†hira': 'Yudhishthira', 'çåstra': 'shastra',
    'Bhagavad-gîtå': 'Bhagavad-gita',
    'Ç': 'S', 'ç': 's', '®': 'r', '√': 'n', '†': 't',
    'å': 'a', 'î': 'i', 'ˆ': 'I', 'µ': 'm', '≠': 'n',
}

BOOK_METADATA = {
    "Bhagavad-gita-Swami-BG-Narasingha.pdf": {
        "source": "Bhagavad Gita",
        "base_url": "https://vedabase.io/en/library/bg/",
    },
    "Mahabharata (Unabridged in English).pdf": {
        "source": "Mahabharata",
        "base_url": "https://vedabase.io/en/library/mahabharata/",
    },
    "Valmiki-Ramayana-Eng-Translation-Griffith.pdf": {
        "source": "Ramayana",
        "base_url": "https://vedabase.io/en/library/ramayana/",
    },
}


def fix_encoding(text: str) -> str:
    for wrong, right in PDF_ENCODING_FIXES.items():
        text = text.replace(wrong, right)
    return text


def extract_chapter(text: str) -> str | None:
    """Extract chapter number/name from text."""
    patterns = [
        r'CHAPTER\s+(\d+)',
        r'Chapter\s+(\d+)',
        r'chapter\s+(\d+)',
        r'(\d+)\.\s*[A-Z][a-z]+',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return f"Chapter {match.group(1)}"
    return None


def extract_verse(text: str) -> str | None:
    """Extract verse number from text."""
    patterns = [
        r'VERSE\s+(\d+)',
        r'Verse\s+(\d+)',
        r'verse\s+(\d+)',
        r'(\d+)\.\s*\d+',
        r'Text\s+(\d+)',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def build_source_url(source: str, chapter: str | None, verse: str | None) -> str | None:
    """Build URL to original text online."""
    if source == "Bhagavad Gita" and chapter:
        ch_num = re.search(r'(\d+)', chapter)
        if ch_num and verse:
            return f"https://vedabase.io/en/library/bg/{ch_num.group(1)}/{verse}/"
        elif ch_num:
            return f"https://vedabase.io/en/library/bg/{ch_num.group(1)}/"
    elif source == "Mahabharata" and chapter:
        ch_num = re.search(r'(\d+)', chapter)
        if ch_num:
            return f"https://vedabase.io/en/library/mahabharata/{ch_num.group(1)}/"
    elif source == "Ramayana" and chapter:
        ch_num = re.search(r'(\d+)', chapter)
        if ch_num:
            return f"https://vedabase.io/en/library/ramayana/{ch_num.group(1)}/"
    return None


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            reader = PdfReader(str(path))
            text = "\n".join((p.extract_text() or "") for p in reader.pages)
            return fix_encoding(text)
        except Exception:
            return path.read_text(encoding="utf-8", errors="ignore")
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100):
    """Split on sentence boundaries, not mid-word."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current = [], ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(current) + len(s) < chunk_size:
            current = (current + " " + s).strip()
        else:
            if current:
                chunks.append(current)
            current = s
    if current:
        chunks.append(current.strip())
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=100)
    args = ap.parse_args()

    files = sorted(p for p in RAW_DIR.iterdir() if p.suffix.lower() in (".txt", ".pdf"))
    if not files:
        raise SystemExit(f"No .txt/.pdf files found in {RAW_DIR}. Add documents first!")

    print(f"Loading embedding model {EMBED_MODEL} ...")
    model = SentenceTransformer(EMBED_MODEL)

    all_chunks, meta = [], []
    for f in files:
        text = read_file(f)
        chunks = chunk_text(text, args.chunk_size, args.overlap)
        print(f"  {f.name}: {len(chunks)} chunks")
        
        book_meta = BOOK_METADATA.get(f.name, {"source": f.name, "base_url": ""})
        
        for i, c in enumerate(chunks):
            all_chunks.append(c)
            chapter = extract_chapter(c)
            verse = extract_verse(c)
            source_url = build_source_url(book_meta["source"], chapter, verse)
            
            meta.append({
                "doc": f.name,
                "chunk_id": i,
                "source": book_meta["source"],
                "chapter": chapter,
                "verse": verse,
                "url": source_url,
            })

    print(f"Embedding {len(all_chunks)} chunks on CPU ...")
    embeddings = model.encode(all_chunks, show_progress_bar=True,
                              convert_to_numpy=True, normalize_embeddings=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product == cosine on normalized vectors
    index.add(embeddings.astype(np.float32))

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(PROC_DIR / "index.faiss"))
    with open(PROC_DIR / "chunks.json", "w", encoding="utf-8") as fh:
        json.dump({"chunks": all_chunks, "meta": meta}, fh, ensure_ascii=False)

    # Build BM25 keyword index
    print("Building BM25 keyword index ...")
    tokenized_chunks = [c.lower().split() for c in all_chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    with open(PROC_DIR / "bm25.pkl", "wb") as fh:
        pickle.dump(bm25, fh)

    print(f"Done. Index saved to {PROC_DIR} ({len(all_chunks)} chunks, dim={dim}).")


if __name__ == "__main__":
    main()
