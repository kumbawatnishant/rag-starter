"""Measure retrieval accuracy on eval/data.jsonl.

Each line: {"question": ..., "answer_contains": ...}
Hit if any of the top-k retrieved chunks contains the reference answer.
"""
import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).resolve().parent.parent
EVAL_FILE = BASE / "eval" / "data.jsonl"
K = 4


def main():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    index = faiss.read_index(str(BASE / "data" / "processed" / "index.faiss"))
    chunks = json.loads((BASE / "data" / "processed" / "chunks.json")
                        .read_text(encoding="utf-8"))["chunks"]

    rows = [json.loads(l) for l in EVAL_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    hits = 0
    for r in rows:
        q_emb = model.encode([r["question"]], convert_to_numpy=True,
                             normalize_embeddings=True)
        _, ids = index.search(q_emb.astype("float32"), K)
        top = " ".join(chunks[i] for i in ids[0]).lower()
        ok = any(a.lower() in top for a in r["answer_contains"])
        hits += ok
        print(f"{'HIT ' if ok else 'MISS'} | {r['question'][:60]}")
    print(f"\nRetrieval hit-rate @k={K}: {hits}/{len(rows)} = {hits/len(rows):.0%}")


if __name__ == "__main__":
    main()
