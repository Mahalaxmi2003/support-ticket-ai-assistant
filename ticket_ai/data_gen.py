"""Generate a synthetic, labelled support-ticket dataset.

The tickets are produced from templates with random fillers, typos and
some deliberately ambiguous wording, so the classifier has to learn from
word patterns rather than memorise exact sentences. A small share of labels
is flipped on purpose to mimic real-world labelling mistakes.

All data is synthetic. No real customer data is used.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

CATEGORIES = {
    "login_access": [
        "I can't log in to my account, it says {err}",
        "password reset link is not working {when}",
        "my account got locked after {n} wrong attempts",
        "two factor code never arrives on my phone {when}",
        "unable to sign in from the mobile app, {err}",
        "OTP is expired every time I try to login",
        "sso login redirects back to the login page {when}",
    ],
    "billing": [
        "I was charged twice for my subscription {when}",
        "need a refund for order {order}",
        "invoice amount is wrong, please check bill {order}",
        "payment failed but money was debited from my bank {when}",
        "how do I change my billing address on the invoice",
        "my card was declined while upgrading the plan",
        "extra GST added on my last bill {order}",
    ],
    "technical_issue": [
        "the app crashes when I open the reports page {when}",
        "dashboard is very slow and keeps loading {when}",
        "getting error 500 when I upload a file",
        "export to excel is not working, {err}",
        "page shows blank screen after the latest update",
        "sync between mobile and web is broken {when}",
        "API returns timeout error for {order}",
    ],
    "account_management": [
        "please update the email address on my profile",
        "how can I add a new user to my team account",
        "I want to delete my account permanently",
        "change the phone number linked to my account",
        "need to transfer account ownership to my manager",
        "how do I downgrade my plan to the basic tier",
        "please update my company name in the profile",
    ],
    "delivery": [
        "my order {order} has not been delivered {when}",
        "tracking shows delivered but I did not receive the package",
        "delivery is delayed for order {order}",
        "received a damaged product in order {order}",
        "wrong item delivered, I ordered something else",
        "can I change the delivery address for order {order}",
        "courier did not come for pickup {when}",
    ],
}

URGENT_WORDS = ["urgent", "asap", "immediately", "critical", "production is down"]
ERRORS = ["invalid credentials", "error code 401", "something went wrong", "session expired"]
WHENS = ["since yesterday", "for the last 3 days", "today morning", "again", "since last week", ""]
FILLERS = ["hi team,", "hello,", "please help.", "thanks.", "kindly check.", ""]


def _maybe_typo(text: str, rng: random.Random) -> str:
    """Swap two neighbouring letters in one word, roughly 1 time in 5."""
    if rng.random() > 0.2:
        return text
    words = text.split()
    idx = rng.randrange(len(words))
    w = words[idx]
    if len(w) > 3:
        i = rng.randrange(len(w) - 1)
        w = w[:i] + w[i + 1] + w[i] + w[i + 2 :]
        words[idx] = w
    return " ".join(words)


def _priority(text: str, category: str, rng: random.Random) -> str:
    lowered = text.lower()
    if any(u in lowered for u in URGENT_WORDS):
        return "high"
    if category in {"billing", "technical_issue"} and ("debited" in lowered or "500" in lowered or "crash" in lowered):
        return "high"
    if category == "account_management":
        return "low" if rng.random() < 0.7 else "medium"
    return "medium" if rng.random() < 0.7 else "low"


def generate(n: int = 1000, seed: int = 42, label_noise: float = 0.04) -> list[dict]:
    rng = random.Random(seed)
    cats = list(CATEGORIES)
    rows = []
    for i in range(n):
        cat = rng.choice(cats)
        template = rng.choice(CATEGORIES[cat])
        body = template.format(
            err=rng.choice(ERRORS),
            when=rng.choice(WHENS),
            n=rng.randint(3, 6),
            order=f"#{rng.randint(10000, 99999)}",
        )
        if rng.random() < 0.25:
            body = f"{rng.choice(URGENT_WORDS)} - {body}"
        text = f"{rng.choice(FILLERS)} {body} {rng.choice(FILLERS)}".strip()
        text = _maybe_typo(" ".join(text.split()), rng)
        priority = _priority(text, cat, rng)
        label = cat
        if rng.random() < label_noise:  # simulate human labelling mistakes
            label = rng.choice([c for c in cats if c != cat])
        rows.append({"ticket_id": f"T{i + 1:05d}", "text": text, "category": label, "priority": priority})
    return rows


def save_csv(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ticket_id", "text", "category", "priority"])
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    out = save_csv(generate(), Path(__file__).resolve().parent.parent / "data" / "tickets.csv")
    print(f"Wrote {out}")
