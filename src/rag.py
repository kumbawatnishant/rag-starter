"""Ask questions against the ingested documents (RAG: hybrid retrieve -> rerank -> generate).

Hybrid search combines:
  - Semantic search (FAISS + MiniLM embeddings)
  - Keyword search (BM25)
Results are fused with Reciprocal Rank Fusion (RRF), then cross-encoder reranked.

Usage:
  python src/rag.py --q "your question"     # single question
  python src/rag.py                         # interactive REPL (maintains conversation history)
"""
import argparse
import json
import math
import pickle
from pathlib import Path

import faiss
import requests
from sentence_transformers import SentenceTransformer, CrossEncoder

BASE = Path(__file__).resolve().parent.parent
PROC_DIR = BASE / "data" / "processed"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # small, CPU-friendly
OLLAMA_MODEL = "phi3:mini"  # change to whatever you pulled: ollama pull llama3.2:3b
RRF_K = 60  # RRF constant

# Honorific normalization so "shree krishna" matches "Sri Krishna" in documents
HONORIFIC_MAP = {
    'shree': 'sri', 'shri': 'sri', 'çri': 'sri', 'śrī': 'sri', 'sree': 'sri',
}

# Query expansion for common spelling variants in Indic/epic texts
SYNONYM_MAP = {
    'nakul': ['nakula', 'nakul'],
    'nakula': ['nakula', 'nakul'],
    'krishna': ['krishna', 'krsna', 'krshna', 'sri krishna'],
    'krsna': ['krishna', 'krsna', 'krshna'],
    'krshna': ['krishna', 'krsna', 'krshna'],
    'arjun': ['arjuna', 'arjun'],
    'arjuna': ['arjuna', 'arjun'],
    'pandav': ['pandava', 'pandavas', 'pandu'],
    'pandava': ['pandava', 'pandavas', 'pandu'],
    'pandavas': ['pandava', 'pandavas', 'pandu'],
    'kuru': ['kuru', 'kurus'],
    'bhima': ['bhima', 'bhîma'],
    'yudhishthira': ['yudhishthira', 'yudhiß†hira'],
}


def normalize_query(q: str) -> str:
    """Normalize honorifics so 'shree krishna' matches 'Sri Krishna' docs."""
    words = q.lower().split()
    return " ".join(HONORIFIC_MAP.get(w, w) for w in words)


def expand_query(q: str) -> str:
    """Add spelling variants to improve BM25 keyword matching."""
    words = q.lower().split()
    expanded = list(words)
    for w in words:
        if w in SYNONYM_MAP:
            for v in SYNONYM_MAP[w]:
                if v not in expanded:
                    expanded.append(v)
    return " ".join(expanded)


def retrieve_semantic(question: str, model, index, chunks, k: int = 20):
    """Top-k via vector similarity (FAISS)."""
    q_emb = model.encode([question], convert_to_numpy=True, normalize_embeddings=True)
    scores, ids = index.search(q_emb.astype("float32"), k)
    return [(chunks[i], float(s), i) for s, i in zip(scores[0], ids[0])]


def retrieve_keyword(question: str, bm25, chunks, k: int = 20):
    """Top-k via BM25 keyword matching."""
    tokenized_q = question.lower().split()
    doc_scores = bm25.get_scores(tokenized_q)
    top_indices = doc_scores.argsort()[::-1][:k]
    return [(chunks[i], float(doc_scores[i]), int(i)) for i in top_indices]


def hybrid_retrieve(question: str, model, index, bm25, chunks, k: int = 20):
    """Combine semantic + keyword results via Reciprocal Rank Fusion."""
    sem_results = retrieve_semantic(question, model, index, chunks, k=k)
    kw_results = retrieve_keyword(question, bm25, chunks, k=k)

    # RRF: score = sum(1 / (RRF_K + rank)) across both lists
    rrf_scores = {}
    for rank, (_, _, idx) in enumerate(sem_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, (_, _, idx) in enumerate(kw_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

    # Sort by combined RRF score descending, return top k
    sorted_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:k]
    return [(chunks[i], rrf_scores[i], i) for i in sorted_indices]


def rerank(question: str, hits, cross_encoder, top_k: int = 4):
    if not hits:
        return hits
    pairs = [[question, c] for c, _, _ in hits]
    ce_scores = cross_encoder.predict(pairs)
    # Sigmoid to map logits -> probabilities in [0, 1]
    probs = [1.0 / (1.0 + math.exp(-float(s))) for s in ce_scores]
    reranked = sorted(zip(hits, probs), key=lambda x: x[1], reverse=True)
    return [(c, p, idx) for (c, _, idx), p in reranked[:top_k]]


def build_prompt(question: str, hits, history: list | None = None) -> str:
    context = "\n\n".join(f"[{i+1}] {c}" for i, (c, _, _) in enumerate(hits))

    history_text = ""
    if history:
        history_text = "\n".join(f"User: {h['q']}\nAssistant: {h['a']}" for h in history[-3:])
        history_text = "Previous conversation:\n" + history_text + "\n\n"

    return (
        "You are a helpful assistant. Answer using ONLY the context below.\n"
        f"There are exactly {len(hits)} numbered contexts. Cite ONLY numbers 1-{len(hits)}.\n"
        "Always provide a complete sentence, never just a number or single word.\n"
        "If the answer is not in the context, say you don't know.\n\n"
        f"{history_text}"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def ask_ollama(prompt: str, model_name: str = OLLAMA_MODEL):
    """Generate with a local Ollama model. Returns None if Ollama is not running."""
    try:
        r = requests.post("http://localhost:11434/api/generate",
                          json={"model": model_name, "prompt": prompt,
                                "stream": False, "options": {"num_predict": 256}},
                          timeout=180)
        r.raise_for_status()
        return r.json()["response"].strip()
    except requests.RequestException:
        return None


def extractive_fallback(question: str, hits):
    """No LLM available: return the best-matching chunk's first sentence."""
    best = hits[0][0]
    return best.split(". ")[0].strip() + "."


def has_entity_overlap(question: str, hits) -> bool:
    """Check if any retrieved chunk shares words with the question."""
    q_words = set(question.lower().split())
    stop = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'who', 'what', 'where',
            'when', 'why', 'how', 'and', 'or', 'of', 'in', 'on', 'at', 'to', 'for',
            'with', 'by', 'from', 'as', 'be', 'been', 'being', 'have', 'has', 'had',
            'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
            'must', 'shall', 'can', 'need', 'dare', 'used', 'i', 'you', 'he', 'she',
            'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his',
            'its', 'our', 'their', 'mine', 'yours', 'hers', 'ours', 'theirs'}
    q_words = q_words - stop
    if not q_words:
        return False  # All stop words — no real entity to match
    for c, _, _ in hits:
        c_words = set(c.lower().split())
        if q_words & c_words:
            return True
    return False


def answer(question: str, model, index, bm25, chunks, meta, cross_encoder, use_llm: bool = True,
           k: int = 4, threshold: float = 0.05, history: list | None = None):
    # Normalize + expand the question before retrieval
    norm_q = normalize_query(question)
    exp_q = expand_query(norm_q)

    # Stage 1: hybrid retrieve (semantic + keyword, fused with RRF)
    candidates = hybrid_retrieve(exp_q, model, index, bm25, chunks, k=20)
    # Stage 2: rerank with cross-encoder for better precision
    hits = rerank(exp_q, candidates, cross_encoder, top_k=k)
    print("\n--- Reranked (top {} of 20 hybrid) ---".format(k))
    for i, (c, s, idx) in enumerate(hits):
        safe = c.encode("ascii", errors="ignore").decode("ascii")
        m = meta[idx] if idx < len(meta) else {}
        source = m.get("source", "Unknown")
        chapter = m.get("chapter", "")
        verse = m.get("verse", "")
        print(f"[{i+1}] (prob {s:.3f}) [{source} {chapter} {verse}] {safe[:100]}...")

    # Threshold check AFTER reranking.
    # Cross-encoder scores are NOT calibrated probabilities.
    # Default 0.05: reject only clearly irrelevant results.
    # Also check entity overlap so relevant-but-low-score answers still pass.
    if not hits:
        return ("I don't have enough information about that in my knowledge base. "
                "Try asking about topics covered in my documents."), [], 0.0
    if hits[0][1] < threshold and not has_entity_overlap(question, hits):
        return ("I don't have enough information about that in my knowledge base. "
                "Try asking about topics covered in my documents."), [], hits[0][1] if hits else 0.0

    prompt = build_prompt(question, hits, history=history)
    if use_llm:
        a = ask_ollama(prompt)
        if a:
            return a, hits, hits[0][1]
        print("(Ollama not reachable - falling back to extractive answer. "
              "Install Ollama and run: ollama pull", OLLAMA_MODEL, ")")
    return extractive_fallback(question, hits), hits, hits[0][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", default=None, help="single question (omit for interactive mode)")
    ap.add_argument("--no-llm", action="store_true", help="skip Ollama, use extractive fallback")
    ap.add_argument("--k", type=int, default=4, help="number of chunks to retrieve")
    ap.add_argument("--threshold", type=float, default=0.05,
                    help="min reranked score; below this, say 'I don't know' (default 0.05)")
    args = ap.parse_args()

    index_path, chunks_path = PROC_DIR / "index.faiss", PROC_DIR / "chunks.json"
    bm25_path = PROC_DIR / "bm25.pkl"
    if not index_path.exists():
        raise SystemExit("Index not found. Run `python src/ingest.py` first.")

    print("Loading model + index ...")
    model = SentenceTransformer(EMBED_MODEL)
    cross_encoder = CrossEncoder(RERANK_MODEL)
    index = faiss.read_index(str(index_path))
    data = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = data["chunks"]
    meta = data.get("meta", [])
    if bm25_path.exists():
        with open(bm25_path, "rb") as fh:
            bm25 = pickle.load(fh)
    else:
        raise SystemExit("BM25 index not found. Run `python src/ingest.py` first.")

    history: list = []

    if args.q:
        print("\n=== Answer ===")
        ans, hits, conf = answer(args.q, model, index, bm25, chunks, meta, cross_encoder,
                     use_llm=not args.no_llm, k=args.k,
                     threshold=args.threshold, history=history)
        print(f"Confidence: {conf:.2%}")
        print(ans)
        return

    print("\nRAG ready. Type a question (or 'quit').")
    while True:
        q = input("\nQ> ").strip()
        if q.lower() in ("quit", "exit", ""):
            break
        a, hits, conf = answer(q, model, index, bm25, chunks, meta, cross_encoder,
                   use_llm=not args.no_llm, k=args.k,
                   threshold=args.threshold, history=history)
        print("A>", a)
        print(f"Confidence: {conf:.2%}")
        history.append({"q": q, "a": a})


if __name__ == "__main__":
    main()
