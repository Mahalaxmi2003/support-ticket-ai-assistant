"""A small prompt library for LLM-drafted replies.

Each prompt is a named template. Keeping them in one place makes it easy to
version, review and test the instructions given to the language model.
"""

from __future__ import annotations

from string import Template

PROMPTS: dict[str, Template] = {
    "draft_reply": Template(
        "You are a polite customer-support agent.\n"
        "Ticket category: $category (priority: $priority)\n"
        "Customer message:\n\"\"\"$ticket\"\"\"\n\n"
        "Use ONLY the help articles below. If they do not answer the question, "
        "say a human agent will follow up. Do not invent policies, refunds or dates.\n\n"
        "Help articles:\n$context\n\n"
        "Write a short reply (max 120 words)."
    ),
    "summarise_ticket": Template(
        "Summarise this support ticket in one sentence for an internal queue.\n"
        "Ticket:\n\"\"\"$ticket\"\"\""
    ),
}


def format_context(articles: list[dict]) -> str:
    if not articles:
        return "(no matching articles)"
    return "\n".join(f"- [{a['id']}] {a['title']}: {a['body']}" for a in articles)


def render(name: str, **values: str) -> str:
    if name not in PROMPTS:
        raise KeyError(f"unknown prompt '{name}'. Available: {sorted(PROMPTS)}")
    return PROMPTS[name].substitute(**values)
