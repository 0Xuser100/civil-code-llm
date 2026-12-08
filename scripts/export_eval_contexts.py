"""Retrieve the top-5 articles for every evaluation question once.

Freezing the contexts means the base and fine-tuned models are scored on the
same retrieved articles, and the GPU box running evaluate.py needs no FAISS.

    uv run --extra retrieval python scripts/export_eval_contexts.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from civil_code_llm.corpus import DEFAULT_CHUNKS_PATH
from civil_code_llm.retrieval import DEFAULT_INDEX_PATH, Retriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=Path("data/eval_cases.json"))
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("data/eval_contexts.json"))
    args = parser.parse_args()

    retriever = Retriever(args.index, args.chunks)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    contexts = {
        str(case["id"]): [
            {"article_number": a.article_number, "text_ar": a.text_ar, "text_en": a.text_en}
            for a in retriever.search(case["question"], args.top_k)
        ]
        for case in cases
    }
    args.out.write_text(json.dumps(contexts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote contexts for {len(contexts)} questions to {args.out}")


if __name__ == "__main__":
    main()
