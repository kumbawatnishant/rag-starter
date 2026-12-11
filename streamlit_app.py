"""Streamlit UI for the RAG system — chat interface with better UX."""
import os
import pickle
import math
from pathlib import Path

import faiss
import json
import streamlit as st
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

BASE = Path(__file__).resolve().parent
PROC_DIR = BASE / "data" / "processed"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60

HONORIFIC_MAP = {
    'shree': 'sri', 'shri': 'sri', 'çri': 'sri', 'śrī': 'sri', 'sree': 'sri',
}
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
    words = q.lower().split()
    return " ".join(HONORIFIC_MAP.get(w, w) for w in words)


def expand_query(q: str) -> str:
    words = q.lower().split()
    expanded = list(words)
    for w in words:
        if w in SYNONYM_MAP:
            for v in SYNONYM_MAP[w]:
                if v not in expanded:
                    expanded.append(v)
    return " ".join(expanded)


def retrieve_semantic(question, model, index, chunks, k=20):
    q_emb = model.encode([question], convert_to_numpy=True, normalize_embeddings=True)
    scores, ids = index.search(q_emb.astype("float32"), k)
    return [(chunks[i], float(s), i) for s, i in zip(scores[0], ids[0])]


def retrieve_keyword(question, bm25, chunks, k=20):
    tokenized_q = question.lower().split()
    doc_scores = bm25.get_scores(tokenized_q)
    top_indices = doc_scores.argsort()[::-1][:k]
    return [(chunks[i], float(doc_scores[i]), int(i)) for i in top_indices]


def hybrid_retrieve(question, model, index, bm25, chunks, k=20):
    sem_results = retrieve_semantic(question, model, index, chunks, k=k)
    kw_results = retrieve_keyword(question, bm25, chunks, k=k)
    rrf_scores = {}
    for rank, (_, _, idx) in enumerate(sem_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, (_, _, idx) in enumerate(kw_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
    sorted_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:k]
    return [(chunks[i], rrf_scores[i], i) for i in sorted_indices]


def rerank(question, hits, cross_encoder, top_k=4):
    if not hits:
        return hits
    pairs = [[question, c] for c, _, _ in hits]
    ce_scores = cross_encoder.predict(pairs)
    probs = [1.0 / (1.0 + math.exp(-float(s))) for s in ce_scores]
    reranked = sorted(zip(hits, probs), key=lambda x: x[1], reverse=True)
    return [(c, p) for (c, _, _), p in reranked[:top_k]]


def has_entity_overlap(question, hits):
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
        return False
    for c, _ in hits:
        c_words = set(c.lower().split())
        if q_words & c_words:
            return True
    return False


def ask_openai(prompt, api_key):
    import requests
    try:
        r = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 512,
            },
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"(OpenAI error: {e})"


def ask_groq(prompt, api_key):
    import requests
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 512,
            },
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"(Groq error: {e})"


def answer(question, model, index, bm25, chunks, cross_encoder, k=4, threshold=0.05,
           use_llm=True, openai_key=None, groq_key=None):
    norm_q = normalize_query(question)
    exp_q = expand_query(norm_q)

    candidates = hybrid_retrieve(exp_q, model, index, bm25, chunks, k=20)
    hits = rerank(exp_q, candidates, cross_encoder, top_k=k)

    if not hits:
        return "I don't have enough information about that in my knowledge base.", hits

    if hits[0][1] < threshold and not has_entity_overlap(question, hits):
        return "I don't have enough information about that in my knowledge base.", hits

    context = "\n\n".join(f"[{i+1}] {c}" for i, (c, _) in enumerate(hits))
    prompt = (
        "You are a helpful assistant. Answer using ONLY the context below.\n"
        f"There are exactly {len(hits)} numbered contexts. Cite ONLY numbers 1-{len(hits)}.\n"
        "Always provide a complete sentence.\n"
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    llm_errors = []
    if use_llm:
        if groq_key:
            a = ask_groq(prompt, groq_key)
            if not a.startswith("(Groq error"):
                return a, hits, "🤖 Groq LLM Answer"
            llm_errors.append(a)
        if openai_key:
            a = ask_openai(prompt, openai_key)
            if not a.startswith("(OpenAI error"):
                return a, hits, "🤖 OpenAI LLM Answer"
            llm_errors.append(a)
    # Extractive fallback: combine all retrieved chunks into a coherent answer
    best_chunks = [c for c, _ in hits]
    combined = "\n\n".join(best_chunks)
    if llm_errors:
        return f"⚠️ LLM call failed ({llm_errors[0][:100]}). Showing best matching context instead:\n\n{combined}", hits, "📄 Extractive Answer (LLM failed)"
    return combined, hits, "📄 Extractive Answer (no LLM key)"


@st.cache_resource
def load_resources():
    index_path = PROC_DIR / "index.faiss"
    chunks_path = PROC_DIR / "chunks.json"
    bm25_path = PROC_DIR / "bm25.pkl"

    missing = [p for p in (index_path, chunks_path, bm25_path) if not p.exists()]
    if missing:
        return None, None, None, None, None, missing, None

    model = SentenceTransformer(EMBED_MODEL)
    cross_encoder = CrossEncoder(RERANK_MODEL)
    index = faiss.read_index(str(index_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))["chunks"]
    with open(bm25_path, "rb") as fh:
        bm25 = pickle.load(fh)
    return model, cross_encoder, index, chunks, bm25, None, index_path


def main():
    st.set_page_config(page_title="RAG Starter", page_icon="🔍", layout="wide")

    # Custom CSS for chat styling
    st.markdown("""
    <style>
    .stApp { max-width: 900px; margin: 0 auto; }
    .stChatMessage { padding: 1rem; border-radius: 0.75rem; margin-bottom: 1rem; }
    .stChatMessage.user { background-color: #e3f2fd; }
    .stChatMessage.assistant { background-color: #f5f5f5; }
    .answer-box {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 0.75rem;
        padding: 1.25rem;
        margin-top: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .answer-title {
        font-weight: 600;
        color: #1a73e8;
        margin-bottom: 0.5rem;
        font-size: 1.1rem;
    }
    .stExpander { margin-top: 1rem; border: 1px solid #e0e0e0; border-radius: 0.75rem; }
    </style>
    """, unsafe_allow_html=True)

    st.title("🔍 RAG Starter")
    st.caption("Ask questions about your documents — hybrid semantic + keyword search with reranking.")

    # Load API keys from secrets (support both exact and lowercase variants)
    openai_key = None
    groq_key = None
    try:
        openai_key = st.secrets.get("OPENAI_API_KEY") or st.secrets.get("openai_api_key")
        groq_key = st.secrets.get("GROQ_API_KEY") or st.secrets.get("groq_api_key")
    except Exception:
        pass

    # Show active LLM provider in sidebar
    if groq_key:
        st.sidebar.success("🤖 LLM: Groq (free) active")
        use_groq = True
        use_llm = True
    elif openai_key:
        st.sidebar.success("🤖 LLM: OpenAI active")
        use_groq = False
        use_llm = True
    else:
        st.sidebar.info("📄 Extractive mode (no LLM key)")
        use_groq = False
        use_llm = False

    use_llm = st.sidebar.checkbox("Enable LLM answers", value=use_llm)
    if use_llm and not (openai_key or groq_key):
        st.sidebar.warning("Add OPENAI_API_KEY or GROQ_API_KEY to Streamlit secrets for LLM answers.")
        use_llm = False

    model, cross_encoder, index, chunks, bm25, missing, index_path = load_resources()

    if missing:
        st.error("Index not found. Build it from your raw documents:")
        st.code("cd rag-starter\npython src/ingest.py")
        st.info("The `data/raw/` files are in the repo. Run `ingest.py` locally, then upload `data/processed/` (index.faiss, chunks.json, bm25.pkl) as files to this app.")
        if st.button("🔧 Build index now (runs ingest.py)"):
            import subprocess
            with st.spinner("Building index... this may take 1–2 minutes"):
                result = subprocess.run(
                    ["python", "src/ingest.py"],
                    capture_output=True, text=True, timeout=300,
                )
                st.code(result.stdout)
                if result.returncode != 0:
                    st.error(result.stderr)
                else:
                    st.success("Index built! Refresh the page.")
        return

    st.sidebar.success(f"Loaded {len(chunks)} document chunks")
    st.sidebar.divider()
    if st.sidebar.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.sidebar.divider()
    st.sidebar.caption("LLM status:")
    if groq_key:
        st.sidebar.caption(f"✅ GROQ_API_KEY loaded ({groq_key[:8]}...)")
    elif openai_key:
        st.sidebar.caption(f"✅ OPENAI_API_KEY loaded ({openai_key[:8]}...)")
    else:
        st.sidebar.caption("⚠️ No LLM key — extractive mode")
        st.sidebar.code('GROQ_API_KEY = "gsk_..."', language="toml")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if q := st.chat_input("Ask a question…"):
        # User message
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)

        # Assistant response
        with st.chat_message("assistant"):
            with st.spinner("Retrieving …"):
                ans, hits, label = answer(
                    q, model, index, bm25, chunks, cross_encoder,
                    k=4, threshold=0.05, use_llm=use_llm,
                    openai_key=openai_key if not use_groq else None,
                    groq_key=groq_key if use_groq else None,
                )

            # Answer box (prominent)
            st.markdown('<div class="answer-box">', unsafe_allow_html=True)
            st.markdown(f'<div class="answer-title">{label}</div>', unsafe_allow_html=True)
            st.markdown(ans)
            st.markdown('</div>', unsafe_allow_html=True)

            # Collapsed retrieved chunks
            if hits:
                with st.expander("📄 Retrieved sources", expanded=False):
                    for i, (c, s) in enumerate(hits):
                        safe = c.encode("ascii", errors="ignore").decode("ascii")
                        st.markdown(f"**[{i+1}]** (score {s:.3f})")
                        st.write(safe[:400] + ("..." if len(safe) > 400 else ""))

            st.session_state.messages.append({"role": "assistant", "content": ans})


if __name__ == "__main__":
    main()
