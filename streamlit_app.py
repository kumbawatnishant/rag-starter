"""Streamlit UI for the RAG system — chat interface with better UX."""
import os
import pickle
import math
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import faiss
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
    return [(c, p, idx) for (c, _, idx), p in reranked[:top_k]]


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
    for c, _, _ in hits:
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


def build_prompt(question, hits, history=None):
    context = "\n\n".join(f"[{i+1}] {c}" for i, (c, _, _) in enumerate(hits))

    history_text = ""
    if history:
        history_text = "\n".join(f"User: {h['q']}\nAssistant: {h['a']}" for h in history[-3:])
        history_text = "Previous conversation:\n" + history_text + "\n\n"

    return (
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
        f"{history_text}"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def answer(question, model, index, bm25, chunks, meta, cross_encoder, k=4, threshold=0.05,
           use_llm=True, openai_key=None, groq_key=None, groq_models=None, history=None):
    norm_q = normalize_query(question)
    exp_q = expand_query(norm_q)

    candidates = hybrid_retrieve(exp_q, model, index, bm25, chunks, k=20)
    hits = rerank(exp_q, candidates, cross_encoder, top_k=k)

    if not hits:
        return "I don't have enough information about that in my knowledge base.", hits, "📄 No relevant context found", 0.0

    if hits[0][1] < threshold and not has_entity_overlap(question, hits):
        return "I don't have enough information about that in my knowledge base.", hits, "📄 No relevant context found", hits[0][1] if hits else 0.0

    prompt = build_prompt(question, hits, history=history)

    llm_errors = []
    if use_llm:
        if groq_key:
            a, used_model = ask_groq(prompt, groq_key, models=groq_models)
            if not a.startswith("(Groq error"):
                return a, hits, f"🤖 Groq LLM Answer ({used_model})", hits[0][1]
            llm_errors.append(a)
        if openai_key:
            a = ask_openai(prompt, openai_key)
            if not a.startswith("(OpenAI error"):
                return a, hits, "🤖 OpenAI LLM Answer", hits[0][1]
            llm_errors.append(a)
    # Extractive fallback: best-matching sentences only — full chunks stay
    # under "Retrieved sources", they are not the answer.
    best = extractive_answer(question, hits)
    if llm_errors:
        return f"⚠️ LLM unavailable ({llm_errors[0][:200]}). Showing the best-matching passage instead:\n\n{best}", hits, "📄 Extractive Answer (LLM failed)", hits[0][1]
    return best, hits, "📄 Extractive Answer (no LLM key)", hits[0][1]


# Feedback logging
FEEDBACK_DB = BASE / "feedback.db"

def init_feedback_db():
    """Initialize SQLite database for feedback."""
    with sqlite3.connect(FEEDBACK_DB) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                question TEXT,
                answer TEXT,
                rating INTEGER,
                confidence REAL,
                sources TEXT
            )
        """)
        conn.commit()


def log_feedback(question: str, answer: str, rating: int, confidence: float, sources: list):
    """Log user feedback to SQLite."""
    init_feedback_db()
    sources_json = json.dumps(sources)
    with sqlite3.connect(FEEDBACK_DB) as conn:
        conn.execute(
            "INSERT INTO feedback (timestamp, question, answer, rating, confidence, sources) VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(), question, answer, rating, confidence, sources_json)
        )
        conn.commit()


def get_feedback_stats():
    """Get feedback statistics."""
    init_feedback_db()
    with sqlite3.connect(FEEDBACK_DB) as conn:
        cursor = conn.execute("SELECT COUNT(*), AVG(rating) FROM feedback")
        row = cursor.fetchone()
        return {"total": row[0] or 0, "avg_rating": row[1] or 0}


@st.cache_resource
def load_resources():
    index_path = PROC_DIR / "index.faiss"
    chunks_path = PROC_DIR / "chunks.json"
    bm25_path = PROC_DIR / "bm25.pkl"

    missing = [p for p in (index_path, chunks_path, bm25_path) if not p.exists()]
    if missing:
        return None, None, None, None, None, None, missing, None

    model = SentenceTransformer(EMBED_MODEL)
    cross_encoder = CrossEncoder(RERANK_MODEL)
    index = faiss.read_index(str(index_path))
    data = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = data["chunks"]
    meta = data.get("meta", [])
    with open(bm25_path, "rb") as fh:
        bm25 = pickle.load(fh)
    return model, cross_encoder, index, chunks, meta, bm25, None, index_path


def format_sources(hits, meta):
    """Format source information for display."""
    sources = []
    for i, (chunk, score, idx) in enumerate(hits):
        m = meta[idx] if idx < len(meta) else {}
        source = m.get("source", "Unknown")
        chapter = m.get("chapter", "")
        verse = m.get("verse", "")
        url = m.get("url", "")
        
        source_str = f"{source}"
        if chapter:
            source_str += f" — {chapter}"
        if verse:
            source_str += f", Verse {verse}"
        
        sources.append({
            "index": i + 1,
            "source": source_str,
            "url": url,
            "score": score,
            "preview": chunk[:300] + ("..." if len(chunk) > 300 else "")
        })
    return sources


def run_retrieval_eval(model, index, chunks, k=4):
    """Run retrieval evaluation on the eval dataset."""
    import json
    eval_file = BASE / "eval" / "data.jsonl"
    if not eval_file.exists():
        return None
    
    rows = [json.loads(l) for l in eval_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    hits = 0
    results = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, r in enumerate(rows):
        q_emb = model.encode([r["question"]], convert_to_numpy=True,
                             normalize_embeddings=True)
        _, ids = index.search(q_emb.astype("float32"), k)
        top = " ".join(chunks[idx] for idx in ids[0]).lower()
        ok = any(a.lower() in top for a in r["answer_contains"])
        hits += ok
        results.append({
            "question": r["question"],
            "expected": r["answer_contains"],
            "hit": ok,
            "retrieved_ids": ids[0].tolist()
        })
        progress_bar.progress((i + 1) / len(rows))
        status_text.text(f"Evaluating {i+1}/{len(rows)}: {r['question'][:50]}...")
    
    progress_bar.empty()
    status_text.empty()
    
    return {
        "hit_rate": hits / len(rows) if rows else 0,
        "total": len(rows),
        "hits": hits,
        "results": results
    }


def render_evaluation_dashboard(model, index, chunks, meta, cross_encoder, bm25):
    """Render the evaluation dashboard."""
    st.title("📊 Evaluation Dashboard")
    st.caption("Measure retrieval accuracy and answer quality on the test dataset.")
    
    # Load eval data
    eval_file = BASE / "eval" / "data.jsonl"
    if not eval_file.exists():
        st.error("Evaluation dataset not found at `eval/data.jsonl`")
        return
    
    rows = [json.loads(l) for l in eval_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    st.metric("Test Questions", len(rows))
    
    # Run evaluation
    if st.button("🔍 Run Retrieval Evaluation", type="primary"):
        with st.spinner("Running evaluation..."):
            results = run_retrieval_eval(model, index, chunks, k=4)
        
        if results:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Retrieval Hit Rate", f"{results['hit_rate']:.0%}")
            with col2:
                st.metric("Hits", results['hits'])
            with col3:
                st.metric("Total Questions", results['total'])
            
            # Detailed results
            st.subheader("Detailed Results")
            for r in results['results']:
                icon = "✅" if r['hit'] else "❌"
                with st.expander(f"{icon} {r['question']}", expanded=r['hit']):
                    st.write(f"**Expected contains:** {', '.join(r['expected'])}")
                    st.write(f"**Hit:** {'Yes' if r['hit'] else 'No'}")
                    if r['retrieved_ids']:
                        st.write("**Retrieved chunk IDs:**", r['retrieved_ids'])
    
    # Answer quality evaluation (manual)
    st.divider()
    st.subheader("Answer Quality Evaluation")
    st.info("Run the evaluation above first, then manually rate answer quality for each question.")
    
    if "eval_results" not in st.session_state:
        st.session_state.eval_results = None
    
    if st.button("🤖 Generate Answers for All Questions"):
        with st.spinner("Generating answers..."):
            eval_results = []
            progress_bar = st.progress(0)
            for i, r in enumerate(rows):
                q = r["question"]
                ans, hits, label, confidence = answer(
                    q, model, index, bm25, chunks, meta, cross_encoder,
                    k=4, threshold=0.05, use_llm=False,
                    history=None,
                )
                eval_results.append({
                    "question": q,
                    "answer": ans,
                    "confidence": confidence,
                    "expected": r["answer_contains"],
                    "retrieval_hit": any(a.lower() in " ".join(h[0] for h in hits).lower() for a in r["answer_contains"])
                })
                progress_bar.progress((i + 1) / len(rows))
            progress_bar.empty()
            st.session_state.eval_results = eval_results
        st.success("Answers generated!")
    
    if st.session_state.eval_results:
        st.write("Rate each answer (1-5):")
        for i, r in enumerate(st.session_state.eval_results):
            with st.expander(f"Q{i+1}: {r['question']}", expanded=False):
                st.write(f"**Answer:** {r['answer']}")
                st.write(f"**Confidence:** {r['confidence']:.0%}")
                st.write(f"**Retrieval Hit:** {'✅' if r['retrieval_hit'] else '❌'}")
                st.write(f"**Expected contains:** {', '.join(r['expected'])}")
                rating = st.slider("Quality Rating (1-5)", 1, 5, 3, key=f"rating_{i}")
                r["quality_rating"] = rating
        
        if st.button("💾 Save Quality Ratings"):
            # Calculate average quality
            avg_quality = sum(r.get("quality_rating", 3) for r in st.session_state.eval_results) / len(st.session_state.eval_results)
            st.success(f"Average quality rating: {avg_quality:.1f}/5")


def render_feedback_log():
    """Render the feedback log page."""
    st.title("📝 Feedback Log")
    st.caption("View all user feedback submitted via the chat interface.")
    
    init_feedback_db()
    with sqlite3.connect(FEEDBACK_DB) as conn:
        cursor = conn.execute("""
            SELECT id, timestamp, question, answer, rating, confidence, sources
            FROM feedback ORDER BY id DESC
        """)
        rows = cursor.fetchall()
    
    if not rows:
        st.info("No feedback recorded yet. Use the 👍/👎 buttons in the chat to submit feedback.")
        return
    
    st.metric("Total Feedback", len(rows))
    avg_rating = sum(r[4] for r in rows) / len(rows)
    st.metric("Average Rating", f"{avg_rating:.1f}/5" if avg_rating else "N/A")
    
    # Filter options
    col1, col2 = st.columns(2)
    with col1:
        filter_rating = st.selectbox("Filter by rating", ["All", "👍 Helpful (1)", "👎 Not helpful (0)"])
    with col2:
        search = st.text_input("Search questions", placeholder="Type to filter...")
    
    filtered_rows = rows
    if filter_rating == "👍 Helpful (1)":
        filtered_rows = [r for r in rows if r[4] == 1]
    elif filter_rating == "👎 Not helpful (0)":
        filtered_rows = [r for r in rows if r[4] == 0]
    
    if search:
        filtered_rows = [r for r in filtered_rows if search.lower() in r[2].lower()]
    
    for row in filtered_rows:
        fb_id, timestamp, question, answer, rating, confidence, sources_json = row
        rating_label = "👍 Helpful" if rating == 1 else "👎 Not helpful"
        
        with st.expander(f"{rating_label} | {timestamp[:19]} | {question[:60]}..."):
            st.write(f"**Question:** {question}")
            st.write(f"**Answer:** {answer[:500]}{'...' if len(answer) > 500 else ''}")
            st.write(f"**Rating:** {rating_label}")
            st.write(f"**Confidence:** {confidence:.0%}")
            
            if sources_json:
                try:
                    sources = json.loads(sources_json)
                    st.write("**Sources:**")
                    for s in sources:
                        st.write(f"  - [{s['index']}] {s['source']} (score {s['score']:.3f})")
                except:
                    pass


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
    .confidence-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        font-size: 0.85rem;
        font-weight: 500;
        margin-left: 0.5rem;
    }
    .confidence-high { background-color: #e8f5e9; color: #2e7d32; }
    .confidence-medium { background-color: #fff3e0; color: #e65100; }
    .confidence-low { background-color: #fce4ec; color: #c62828; }
    .source-link {
        color: #1a73e8;
        text-decoration: none;
        font-weight: 500;
    }
    .source-link:hover { text-decoration: underline; }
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

    model, cross_encoder, index, chunks, meta, bm25, missing, index_path = load_resources()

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
    
    # Feedback stats
    stats = get_feedback_stats()
    if stats["total"] > 0:
        st.sidebar.metric("Feedback received", stats["total"])
        st.sidebar.metric("Avg rating", f"{stats['avg_rating']:.1f}/5")
    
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

    # Navigation
    page = st.sidebar.radio("Navigation", ["💬 Chat", "📊 Evaluation", "📝 Feedback Log"])

    if page == "📊 Evaluation":
        render_evaluation_dashboard(model, index, chunks, meta, cross_encoder, bm25)
        return
    elif page == "📝 Feedback Log":
        render_feedback_log()
        return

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
                # Build history from session state (last 3 exchanges)
                history = []
                for i in range(0, len(st.session_state.messages) - 1, 2):
                    if i + 1 < len(st.session_state.messages):
                        history.append({
                            "q": st.session_state.messages[i]["content"],
                            "a": st.session_state.messages[i + 1]["content"]
                        })
                
                ans, hits, label, confidence = answer(
                    q, model, index, bm25, chunks, meta, cross_encoder,
                    k=4, threshold=0.05, use_llm=use_llm,
                    openai_key=openai_key,
                    groq_key=groq_key,
                    groq_models=groq_models,
                    history=history[-3:] if history else None,
                )

            # Confidence badge
            if confidence >= 0.5:
                conf_class = "confidence-high"
                conf_label = "High confidence"
            elif confidence >= 0.25:
                conf_class = "confidence-medium"
                conf_label = "Medium confidence"
            else:
                conf_class = "confidence-low"
                conf_label = "Low confidence"

            # Answer box (prominent)
            st.markdown('<div class="answer-box">', unsafe_allow_html=True)
            st.markdown(f'<div class="answer-title">{label} <span class="confidence-badge {conf_class}">{conf_label} ({confidence:.0%})</span></div>', unsafe_allow_html=True)
            st.markdown(ans)
            st.markdown('</div>', unsafe_allow_html=True)

            # Sources with citations
            if hits:
                sources = format_sources(hits, meta)
                with st.expander("📄 Retrieved sources", expanded=False):
                    for src in sources:
                        col1, col2 = st.columns([4, 1])
                        with col1:
                            st.markdown(f"**[{src['index']}]** {src['source']} (score {src['score']:.3f})")
                            if src['url']:
                                st.markdown(f'<a href="{src["url"]}" target="_blank" class="source-link">🔗 View original text</a>', unsafe_allow_html=True)
                            st.write(src['preview'])
                        with col2:
                            pass  # Placeholder for future use

            # Feedback buttons
            st.markdown("---")
            col1, col2, col3 = st.columns([1, 1, 6])
            with col1:
                if st.button("👍 Helpful", key=f"helpful_{len(st.session_state.messages)}"):
                    sources_data = format_sources(hits, meta) if hits else []
                    log_feedback(q, ans, 1, confidence, sources_data)
                    st.toast("Thanks for your feedback! 👍")
                    st.rerun()
            with col2:
                if st.button("👎 Not helpful", key=f"not_helpful_{len(st.session_state.messages)}"):
                    sources_data = format_sources(hits, meta) if hits else []
                    log_feedback(q, ans, 0, confidence, sources_data)
                    st.toast("Thanks for your feedback! We'll improve. 👎")
                    st.rerun()

            st.session_state.messages.append({"role": "assistant", "content": f"**{label}**\n\n{ans}"})


if __name__ == "__main__":
    main()
