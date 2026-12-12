"""End-to-end triage: classify -> retrieve articles -> build prompt -> draft reply.

The LLM step is optional. If the environment variables LLM_API_URL and
LLM_API_KEY point to an OpenAI-compatible chat endpoint, the prompt is sent
there. Otherwise a rule-based draft is built from the top article, so the
project runs fully offline (and the tests never call an external API).
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import asdict, dataclass

from .classifier import TicketClassifier
from .prompts import format_context, render
from .retriever import KnowledgeBaseRetriever

LOW_CONFIDENCE = 0.45


@dataclass
class TriageResult:
    category: str
    priority: str
    confidence: float
    needs_human_review: bool
    articles: list[dict]
    prompt: str
    reply: str
    reply_source: str

    def to_dict(self) -> dict:
        return asdict(self)


def call_llm(prompt: str, timeout: int = 20) -> str | None:
    url, key = os.getenv("LLM_API_URL"), os.getenv("LLM_API_KEY")
    if not url or not key:
        return None
    payload = {
        "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"].strip()


def template_reply(articles: list[dict]) -> str:
    if not articles:
        return "Thanks for reaching out. A support agent will review your ticket and get back to you shortly."
    top = articles[0]
    return f"Thanks for contacting us. {top['body']} If this does not solve it, reply to this message and an agent will help."


class SupportAssistant:
    def __init__(self, classifier: TicketClassifier, retriever: KnowledgeBaseRetriever):
        self.classifier = classifier
        self.retriever = retriever

    def triage(self, ticket: str) -> TriageResult:
        pred = self.classifier.predict(ticket)
        articles = self.retriever.search(ticket, top_k=2, category=pred["category"])
        prompt = render(
            "draft_reply",
            category=pred["category"],
            priority=pred["priority"],
            ticket=ticket,
            context=format_context(articles),
        )
        reply, source = None, "template"
        try:
            reply = call_llm(prompt)
            if reply:
                source = "llm"
        except Exception:  # network or API error -> fall back safely
            reply = None
        if not reply:
            reply = template_reply(articles)
        return TriageResult(
            category=pred["category"],
            priority=pred["priority"],
            confidence=pred["confidence"],
            needs_human_review=pred["confidence"] < LOW_CONFIDENCE or pred["priority"] == "high",
            articles=[{"id": a["id"], "title": a["title"], "score": a["score"]} for a in articles],
            prompt=prompt,
            reply=reply,
            reply_source=source,
        )
