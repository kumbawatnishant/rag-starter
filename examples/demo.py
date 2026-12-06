"""One-shot end-to-end demo: ingest the sample doc (if needed) and answer a question."""
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent


def run(cmd):
    print(f"$ {' '.join(cmd)}\n")
    subprocess.run(cmd, cwd=BASE, check=True)


if not (BASE / "data" / "processed" / "index.faiss").exists():
    run([sys.executable, "src/ingest.py"])

run([sys.executable, "src/rag.py", "--q",
     "How does RAG reduce hallucinations compared to a plain LLM?"])
