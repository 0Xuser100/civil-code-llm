"""FAISS + BGE-M3 retrieval over the index built by egyptian-civil-code-rag.

Optional: install with ``uv sync --extra retrieval``. The rest of the package
does not import this module, so training and evaluation run without FAISS.
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from civil_code_llm.corpus import DEFAULT_CHUNKS_PATH, Article, load_articles

DEFAULT_INDEX_PATH = Path("../egyptian-civil-code-rag/data/processed/civil_code.faiss")
EMBEDDING_MODEL = "BAAI/bge-m3"


class Retriever:
    def __init__(
        self,
        index_path: Path = DEFAULT_INDEX_PATH,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        device: str = "cpu",
    ) -> None:
        self.index = faiss.read_index(str(index_path))
        self.articles = load_articles(chunks_path)
        self.by_number = {a.article_number: a for a in self.articles}
        self.model = SentenceTransformer(EMBEDDING_MODEL, device=device)

    def search(self, query: str, k: int = 5) -> list[Article]:
        embedding = self.model.encode([query], normalize_embeddings=True)
        _, indices = self.index.search(np.asarray(embedding, dtype="float32"), k)
        return [self.articles[i] for i in indices[0] if i >= 0]

    def get(self, article_number: int) -> Article | None:
        return self.by_number.get(article_number)

    def hard_negatives(self, question: str, gold: Article, k: int = 8) -> list[Article]:
        return [a for a in self.search(question, k) if a.article_number != gold.article_number]
