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

# Groq retired llama-3.1-8b-instant / llama-3.3-70b-versatile for free and
# developer tiers on 2026-08-16 (HTTP 404 model_not_found thereafter).
# Recommended replacements: openai/gpt-oss-20b (fast, free) then 120b.
# Override anytime with a GROQ_MODEL secret/env var; retired IDs auto-remap.
GROQ_FALLBACK_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
DEPRECATED_GROQ_MODELS = {
    "llama-3.1-8b-instant": "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile": "openai/gpt-oss-120b",
    "qwen/qwen3.6-27b": "openai/gpt-oss-120b",
    "qwen/qwen3-32b": "openai/gpt-oss-120b",
    "meta-llama/llama-4-scout-17b-16e-instruct": "openai/gpt-oss-120b",
}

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


def _clean_api_key(value):
    if value is None or isinstance(value, dict):
        return None
    text = str(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    text = "".join(text.split())
    return text or None


def _normalize_secret_name(name):
    return str(name).rsplit(".", 1)[-1].lower().replace("-", "_").replace(" ", "_")


def _secret_items():
    items = []
    try:
        secrets = st.secrets
        keys = list(secrets.keys())
    except Exception:
        return items
    for key in keys:
        try:
            value = secrets[key]
        except Exception:
            continue
        items.append((str(key), value))
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                items.append((f"{key}.{sub_key}", sub_value))
    return items


def _find_secret(items, *names):
    wanted = {_normalize_secret_name(n) for n in names}
    provider = None
    for w in wanted:
        if w.startswith("groq"):
            provider = "groq"
        elif w.startswith("openai"):
            provider = "openai"
    for key, value in items:
        norm = _normalize_secret_name(key)
        if norm in wanted or (provider and provider in norm):
            cleaned = _clean_api_key(value)
            if cleaned:
                return cleaned
    return None


def _find_secret_exact(items, name):
    wanted = _normalize_secret_name(name)
    for key, value in items:
        if _normalize_secret_name(key) == wanted:
            cleaned = _clean_api_key(value)
            if cleaned:
                return cleaned
    return None


def _resolve_groq_models(configured=None):
    """Ordered Groq models to try. Retired IDs are remapped, never sent."""
    models = []
    remapped = None
    if configured:
        configured = configured.strip()
        if configured in DEPRECATED_GROQ_MODELS:
            remapped = DEPRECATED_GROQ_MODELS[configured]
            models.append(remapped)
        else:
            models.append(configured)
    for m in GROQ_FALLBACK_MODELS:
        if m not in models:
            models.append(m)
    return models, remapped


def _http_error_detail(r):
    try:
        err = r.json().get("error", {})
        msg = err.get("message") or r.text[:200]
        code = err.get("code")
        return f"HTTP {r.status_code} {code + ': ' if code else ''}{msg}"
    except Exception:
        return f"HTTP {r.status_code}: {r.text[:200]}"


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
        if not r.ok:
            return f"(OpenAI error: {_http_error_detail(r)})"
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"(OpenAI error: {e})"


def ask_groq(prompt, api_key, models=None):
    """Try each Groq model in order. Returns (text_or_error, model_tried).

    404 model_not_found / 429 -> next model; 401 (bad key) -> stop, retrying
    with another model cannot fix credentials. max_tokens is raised because
    gpt-oss spends tokens on internal reasoning before the visible answer.
    """
    import requests
    if isinstance(models, str):
        models = [models]
    models = models or GROQ_FALLBACK_MODELS
    last_model = models[0]
    last_error = "(Groq error: no model tried)"
    for model in models:
        last_model = model
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": 1024,
                },
                timeout=60,
            )
        except Exception as e:
            last_error = f"(Groq error: {e})"
            continue
        if r.ok:
            content = (r.json().get("choices") or [{}])[0].get("message", {}).get("content") or ""
            if content.strip():
                return content.strip(), model
            last_error = f"(Groq error: empty content from model={model})"
            continue
        detail = _http_error_detail(r)
        last_error = f"(Groq error: {detail} model={model})"
        if r.status_code in (401, 403):
            break
        if r.status_code in (404, 429):
            continue
        break
    return last_error, last_model


def extractive_answer(question, hits, max_sentences=3):
    """No-LLM fallback: most relevant sentences only, not whole chunks.

    Scores each sentence by overlap with the question's content words
    (with a small penalty for lower-ranked hits), keeps the best few
    in document order. Full chunks remain under 'Retrieved sources'.
    """
    import re
    stop = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'who', 'what', 'where',
            'when', 'why', 'how', 'and', 'or', 'of', 'in', 'on', 'at', 'to', 'for',
            'with', 'by', 'from', 'as', 'be', 'been', 'being', 'have', 'has', 'had',
            'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
            'must', 'shall', 'can', 'need', 'dare', 'used', 'i', 'you', 'he', 'she',
            'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his',
            'its', 'our', 'their', 'mine', 'yours', 'hers', 'ours', 'theirs'}
    q_words = {w.strip('?.,;:!"()').lower() for w in question.split()} - stop
    scored = []
    for rank, (chunk, _score) in enumerate(hits):
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk) if s.strip()]
        for pos, sent in enumerate(sentences):
            words = {w.strip('?.,;:!"()[]').lower() for w in sent.split()}
            overlap = len(q_words & words)
            scored.append((overlap * 10 - rank * 2 - pos * 0.1, rank, pos, sent))
    if not scored:
        return re.split(r"(?<=[.!?])\s+", hits[0][0])[0].strip() + "."
    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = sorted(scored[:max_sentences], key=lambda x: (x[2] if x[1] == 0 else 100 + x[1], x[2]))
    seen, out = set(), []
    for _s, _r, _p, sent in chosen:
        if sent not in seen:
            seen.add(sent)
            out.append(sent if sent.endswith((".", "!", "?")) else sent + ".")
    return " ".join(out)[:800]


def answer(question, model, index, bm25, chunks, cross_encoder, k=4, threshold=0.05,
           use_llm=True, openai_key=None, groq_key=None, groq_models=None):
    norm_q = normalize_query(question)
    exp_q = expand_query(norm_q)

    candidates = hybrid_retrieve(exp_q, model, index, bm25, chunks, k=20)
    hits = rerank(exp_q, candidates, cross_encoder, top_k=k)

    if not hits:
        return "I don't have enough information about that in my knowledge base.", hits, "📄 No relevant context found"

    if hits[0][1] < threshold and not has_entity_overlap(question, hits):
        return "I don't have enough information about that in my knowledge base.", hits, "📄 No relevant context found"

    context = "\n\n".join(f"[{i+1}] {c}" for i, (c, _) in enumerate(hits))
    prompt = (
        "You are a helpful assistant. Answer using ONLY the context below.\n"
        f"There are exactly {len(hits)} numbered contexts. Cite ONLY numbers 1-{len(hits)}.\n"
        "Structure the answer like this:\n"
        "1. First sentence(s): a direct answer to the question, synthesised in your "
        "own words (e.g. for 'who is X': identity, family/role and key traits "
        "mentioned in the context). Do NOT copy-paste context passages verbatim "
        "and never dump the chunks.\n"
        "2. Then at most 2-3 short supporting sentences or bullets, each ending "
        "with its citation like [1].\n"
        "Keep the whole answer under 150 words unless the question asks for detail. "
        "Ignore context passages that do not relate to the question.\n"
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    llm_errors = []
    if use_llm:
        if groq_key:
            a, used_model = ask_groq(prompt, groq_key, models=groq_models)
            if not a.startswith("(Groq error"):
                return a, hits, f"🤖 Groq LLM Answer ({used_model})"
            llm_errors.append(a)
        if openai_key:
            a = ask_openai(prompt, openai_key)
            if not a.startswith("(OpenAI error"):
                return a, hits, "🤖 OpenAI LLM Answer"
            llm_errors.append(a)
    # Extractive fallback: best-matching sentences only — full chunks stay
    # under "Retrieved sources", they are not the answer.
    best = extractive_answer(question, hits)
    if llm_errors:
        return f"⚠️ LLM unavailable ({llm_errors[0][:200]}). Showing the best-matching passage instead:\n\n{best}", hits, "📄 Extractive Answer (LLM failed)"
    return best, hits, "📄 Extractive Answer (no LLM key)"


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

    # Load API keys from secrets (case/quote tolerant; also check env as fallback)
    secret_items = _secret_items()
    secret_names = [k for k, _ in secret_items]
    openai_key = _find_secret(secret_items, "OPENAI_API_KEY") or _clean_api_key(os.environ.get("OPENAI_API_KEY"))
    groq_key = _find_secret(secret_items, "GROQ_API_KEY") or _clean_api_key(os.environ.get("GROQ_API_KEY"))
    # Exact-name lookup only: the fuzzy _find_secret would return the API key
    # itself for a "groq*" name. Retired model IDs are remapped, never sent.
    configured_groq_model = _find_secret_exact(secret_items, "GROQ_MODEL") or _clean_api_key(os.environ.get("GROQ_MODEL"))
    groq_models, groq_remapped_from = _resolve_groq_models(configured_groq_model)
    groq_model = groq_models[0]

    # Show active LLM provider in sidebar
    if groq_key:
        st.sidebar.success("🤖 LLM: Groq (free) active")
        st.sidebar.caption(f"Groq model: `{groq_model}`")
        if groq_remapped_from:
            st.sidebar.warning(
                f"⚠️ Configured Groq model `{configured_groq_model}` was retired by Groq "
                f"(2026-08-16) — auto-remapped to `{groq_remapped_from}`. "
                "Remove/update `GROQ_MODEL` in secrets to silence this."
            )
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
        st.sidebar.caption(f"✅ GROQ_API_KEY loaded ({groq_key[:4]}… , len {len(groq_key)})")
        if not groq_key.startswith("gsk_") or len(groq_key) < 20:
            st.sidebar.warning("⚠️ GROQ_API_KEY looks malformed — paste the full key, not `gsk_...`.")
    elif openai_key:
        st.sidebar.caption(f"✅ OPENAI_API_KEY loaded ({openai_key[:4]}… , len {len(openai_key)})")
        if not openai_key.startswith("sk-") or len(openai_key) < 20:
            st.sidebar.warning("⚠️ OPENAI_API_KEY looks malformed — paste the full key.")
    else:
        st.sidebar.caption("⚠️ No LLM key — extractive mode")
        st.sidebar.code('GROQ_API_KEY = "gsk_..."', language="toml")

    st.sidebar.caption(f"Secret names visible to this app: {secret_names if secret_names else 'none'}")
    groq_named = [k for k in secret_names if "groq" in _normalize_secret_name(k)]
    openai_named = [k for k in secret_names if "openai" in _normalize_secret_name(k)]
    if groq_named and not groq_key:
        st.sidebar.warning(f"⚠️ Found `{groq_named[0]}` but its value is empty/invalid — re-paste it.")
    if openai_named and not openai_key and not groq_key:
        st.sidebar.warning(f"⚠️ Found `{openai_named[0]}` but its value is empty/invalid — re-paste it.")
    with st.sidebar.expander("🔍 Secret diagnostics", expanded=False):
        st.markdown(
            "Secrets are **per-app**. In Streamlit Cloud open **this** app → "
            "⋮ → Settings → Secrets, save exactly (quotes required, no `[secrets]` header):\n\n"
            "`GROQ_API_KEY = \"gsk_...full key...\"`\n\n"
            "Then Save → ⋮ → Reboot. If the list above is `none`, the key was saved "
            "to a different app, not saved, or the TOML failed to parse."
        )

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
                    openai_key=openai_key,
                    groq_key=groq_key,
                    groq_models=groq_models,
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

            st.session_state.messages.append({"role": "assistant", "content": f"**{label}**\n\n{ans}"})


if __name__ == "__main__":
    main()
