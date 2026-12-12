"""Find the most relevant help-centre articles for a ticket (the "R" in RAG)."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import clean_text


class KnowledgeBaseRetriever:
    def __init__(self, articles: list[dict]):
        if not articles:
            raise ValueError("knowledge base is empty")
        self.articles = articles
        corpus = [f"{a['title']} {a['body']}" for a in articles]
        self.vectorizer = TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(corpus)

    @classmethod
    def from_json(cls, path: str | Path) -> "KnowledgeBaseRetriever":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def search(self, query: str, top_k: int = 2, category: str | None = None, min_score: float = 0.05) -> list[dict]:
        """Return up to top_k articles, preferring ones in the predicted category."""
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        ranked = []
        for idx, score in enumerate(scores):
            article = self.articles[idx]
            boosted = score + (0.1 if category and article.get("category") == category else 0.0)
            if score >= min_score:
                ranked.append((boosted, {**article, "score": round(float(score), 3)}))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [a for _, a in ranked[:top_k]]
