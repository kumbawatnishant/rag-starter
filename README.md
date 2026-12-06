# RAG Starter — Your First Retrieval-Augmented Generation Project

A minimal, **CPU-friendly** RAG pipeline built for learning. No GPU required.

## How RAG Works (the 30-second version)

```
Document -> Chunk -> Embed (MiniLM, CPU-safe) -> Store (FAISS)
Question -> Embed -> Search FAISS -> Top-k chunks + Question -> LLM -> Answer
```

**Important:** you do NOT train a RAG model from scratch. You use:
1. A **pre-trained embedding model** (converts text to vectors) — we use `all-MiniLM-L6-v2` (~90MB, fast on CPU)
2. A **vector store** (FAISS) — saves embeddings for fast search
3. A **pre-trained LLM** (generates the answer from retrieved chunks) — via Ollama (local, optional) or an extractive fallback

Training/fine-tuning comes *later* (see Roadmap) — first get retrieval + generation working end-to-end.

## Project Structure

```
rag-starter/
├── data/
│   ├── raw/            # drop your documents here (.txt, .pdf)
│   ├── processed/      # chunks + FAISS index (auto-generated, git-ignored)
│   └── eval.jsonl      # tiny eval set for retrieval accuracy  (in eval/)
├── src/
│   ├── ingest.py       # load docs -> chunk -> embed -> save FAISS index
│   ├── rag.py          # query -> retrieve -> answer (Ollama or extractive)
│   └── evaluate.py     # measure retrieval hit-rate on eval/data.jsonl
├── examples/
│   └── demo.py         # one-shot end-to-end demo
└── requirements.txt
```

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate     Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### Optional: local LLM via Ollama (recommended when you are ready)

RAG's retrieval part runs fine on CPU. For the *generation* part, a local small model keeps everything free and offline:

1. Install [Ollama](https://ollama.com/download)
2. `ollama pull phi3:mini`   (~2.3GB quantized, runs on CPU, good quality/size)

Without Ollama, `rag.py` falls back to an **extractive** answer (returns the best-matching chunk's first sentence) — still useful for learning retrieval.

## Usage

```bash
# 1. Put documents in data/raw/ (a sample file is included), then index:
python src/ingest.py

# 2. Ask a single question:
python src/rag.py --q "What is retrieval-augmented generation?"

# 3. Interactive mode:
python src/rag.py

# 4. Run the demo:
python examples/demo.py

# 5. Check retrieval quality:
python src/evaluate.py
```

## Where to Get Data (dataset ideas)

Pick ONE small corpus to start (~a few MB, not Wikipedia-scale):

| Dataset | What it is | Where | Why good for RAG |
|---|---|---|---|
| **SQuAD** | 100k Q&A pairs on Wikipedia paragraphs | HuggingFace `rajpurkar/squad` | Gold answers let you *measure* retrieval accuracy |
| **Natural Questions (nq_open)** | Real Google search questions + answers | HuggingFace `google-research-datasets/nq_open` | Realistic, messy queries |
| **Trivia QA (rc subset)** | Trivia questions with evidence docs | HuggingFace `mandarjoshi/trivia_qa` | Tests multi-hop retrieval |
| **arXiv abstracts** | 1.7M paper abstracts | HuggingFace `arxiv_dataset` | Great for a "research assistant" RAG |
| **Wikipedia (simple)** | Simple-English Wikipedia | HuggingFace `wikimedia/wikipedia`, config `20231101.simple` | General knowledge, manageable size |
| **Gutenberg books** | Public-domain books | gutenberg.org | Clean, long documents → good chunking practice |
| **Kaggle datasets** | Legal docs, medical QA, product manuals, etc. | kaggle.com/datasets | Domain-specific RAGs impress in portfolios |
| **Your own docs** | PDFs you collect / scrape (docs, articles, notes) | your hard drive | Most motivating — build a RAG on *your* content |

> Tip: start with SQuAD + the included sample file. Once retrieval accuracy feels good, swap in a domain corpus.

## Keeping Your Laptop Happy (CPU-only rules)

- **MiniLM embedding model**: ~90MB, ~50–200 chunks/sec on a modern laptop CPU.
- **Chunk size 500 chars / overlap 100**: keeps index small; embedding ~1,000 docs takes ~1–2 min.
- **Ollama phi3:mini (q4)**: uses ~2–4GB RAM; close heavy apps while generating if RAM is tight. It will be a few seconds per answer on CPU — normal.
- **Never embed Wikipedia-scale data on CPU** without sampling — take a 10–50k-doc subset first.
- FAISS index for ~10k chunks stays in RAM (<100MB). Fine.

## Roadmap (what "becoming an AI engineer" looks like from here)

1. ✅ Baseline RAG (this repo): chunk → MiniLM → FAISS → extractive/Ollama answer
2. Add **BM25 + vector hybrid search** (rank fusion) — big quality win, still CPU-safe
3. Add a **cross-encoder reranker** (`ms-marco-MiniLM-L-6-v2`) on the top-20 retrieved chunks
4. **Evaluate properly**: retrieval hit-rate @k, answer F1 on SQuAD
5. **Fine-tune the embedding model** on MS MARCO triplets (`sentence-transformers` + `MultipleNegativesRankingLoss`) — this is your first real "training" step, still CPU-possible for MiniLM
6. Add **citations** (return source doc + chunk id with each answer)
7. Streamlit/Gradio UI
8. Swap Ollama phi3:mini → llama3.2:3b, or move generation to a free API tier

## Resources

- Sentence-Transformers docs: https://sbert.net
- FAISS wiki: https://github.com/facebookresearch/faiss/wiki
- Ollama library: https://ollama.com/library
- "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., 2020) — the original RAG paper
