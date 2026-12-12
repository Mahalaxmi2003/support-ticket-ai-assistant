import pytest

from ticket_ai import assistant as assistant_mod
from ticket_ai.assistant import SupportAssistant
from ticket_ai.classifier import TicketClassifier
from ticket_ai.data_gen import CATEGORIES, generate
from ticket_ai.preprocess import clean_text
from ticket_ai.prompts import render


# ---------- data and preprocessing ----------

def test_generator_is_reproducible():
    assert generate(n=50, seed=1) == generate(n=50, seed=1)


def test_generator_covers_all_categories(tickets_df):
    assert set(tickets_df["category"]) == set(CATEGORIES)
    assert set(tickets_df["priority"]) <= {"high", "medium", "low"}


def test_clean_text_normalises_case_punctuation_and_order_numbers():
    assert clean_text("Order #12345 NOT delivered!!") == "order ordernum not delivered"


@pytest.mark.parametrize("bad", [None, 42, ""])
def test_clean_text_handles_non_text(bad):
    assert clean_text(bad) == ""


# ---------- model quality ----------

def test_category_model_beats_baseline(trained):
    _, cat_result, _ = trained
    # 5 balanced classes -> random guessing is about 0.20
    assert cat_result.accuracy > 0.85
    assert cat_result.macro_f1 > 0.85


def test_priority_model_is_better_than_majority_class(trained, tickets_df):
    _, _, pri_result = trained
    majority = tickets_df["priority"].value_counts(normalize=True).max()
    assert pri_result.accuracy > majority


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I forgot my password and cannot login", "login_access"),
        ("I was charged twice, please refund me", "billing"),
        ("the app crashes with error 500 on upload", "technical_issue"),
        ("please change the email address on my profile", "account_management"),
        ("my parcel has not been delivered yet", "delivery"),
    ],
)
def test_predicts_unseen_tickets(trained, text, expected):
    clf, _, _ = trained
    assert clf.predict(text)["category"] == expected


def test_urgent_ticket_is_high_priority(trained):
    clf, _, _ = trained
    assert clf.predict("URGENT production is down, app crashes for all users")["priority"] == "high"


def test_save_and_load_roundtrip(trained, tmp_path):
    clf, _, _ = trained
    clf.save(tmp_path)
    loaded = TicketClassifier.load(tmp_path)
    text = "refund for order #555"
    assert loaded.predict(text) == clf.predict(text)


# ---------- retrieval ----------

def test_retriever_finds_relevant_article(retriever):
    results = retriever.search("password reset link expired", top_k=1)
    assert results[0]["id"] == "KB01"


def test_retriever_returns_nothing_for_unrelated_text(retriever):
    assert retriever.search("zzzz qqqq xxxx") == []


def test_empty_knowledge_base_is_rejected():
    from ticket_ai.retriever import KnowledgeBaseRetriever

    with pytest.raises(ValueError):
        KnowledgeBaseRetriever([])


# ---------- prompts and assistant ----------

def test_prompt_contains_ticket_and_grounding_rule():
    prompt = render("draft_reply", category="billing", priority="high", ticket="charged twice", context="- [KB04] ...")
    assert "charged twice" in prompt
    assert "Use ONLY the help articles" in prompt


def test_unknown_prompt_name_raises():
    with pytest.raises(KeyError):
        render("does_not_exist")


def test_assistant_offline_uses_template(trained, retriever, monkeypatch):
    monkeypatch.delenv("LLM_API_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    clf, _, _ = trained
    result = SupportAssistant(clf, retriever).triage("I was charged twice for my subscription")
    assert result.category == "billing"
    assert result.reply_source == "template"
    assert result.articles and result.articles[0]["id"] == "KB04"


def test_assistant_falls_back_when_llm_errors(trained, retriever, monkeypatch):
    def boom(prompt):
        raise TimeoutError("api down")

    monkeypatch.setattr(assistant_mod, "call_llm", boom)
    clf, _, _ = trained
    result = SupportAssistant(clf, retriever).triage("my order has not been delivered")
    assert result.reply_source == "template"
    assert result.reply


def test_assistant_uses_llm_reply_when_available(trained, retriever, monkeypatch):
    monkeypatch.setattr(assistant_mod, "call_llm", lambda prompt: "Mocked LLM reply")
    clf, _, _ = trained
    result = SupportAssistant(clf, retriever).triage("password reset not working")
    assert result.reply == "Mocked LLM reply"
    assert result.reply_source == "llm"


def test_high_priority_is_flagged_for_human_review(trained, retriever, monkeypatch):
    monkeypatch.setattr(assistant_mod, "call_llm", lambda prompt: None)
    clf, _, _ = trained
    result = SupportAssistant(clf, retriever).triage("urgent - payment failed but money was debited")
    assert result.priority == "high"
    assert result.needs_human_review is True
