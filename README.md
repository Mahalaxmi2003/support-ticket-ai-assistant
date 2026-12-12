# Support Ticket AI Assistant (NLP + Retrieval-Augmented Replies)

An AI assistant that **triages customer-support tickets** and **drafts a reply**:

1. **Classifies** each ticket into a category (login, billing, technical issue, account, delivery) and a priority (high / medium / low) using a machine-learning NLP model.
2. **Retrieves** the most relevant help-centre articles for the ticket (the retrieval step of RAG).
3. **Builds an LLM prompt** from a small prompt library, grounding the model in the retrieved articles only.
4. **Drafts a reply** — with an LLM if an API is configured, otherwise with a safe template so it runs fully offline.
5. **Flags tickets for human review** when the model is unsure or the priority is high.

```
ticket text ──► clean ──► TF-IDF ──► Logistic Regression ──► category + priority + confidence
                              │
                              └──► TF-IDF retrieval over knowledge base ──► top articles
                                                                                │
                                        prompt template (category, ticket, articles)
                                                                                │
                                         LLM (optional) ──or── template reply ──► draft reply
```

## Results

Evaluated on a 20% held-out test split (200 tickets). Full report: [`reports/metrics.md`](reports/metrics.md).

| Model | Accuracy | Macro F1 |
|---|---|---|
| Category (5 classes) | 0.970 | 0.970 |
| Priority (3 classes) | 0.700 | 0.694 |

Priority is harder because urgency is often not written in the ticket, and the synthetic labels include some randomness on purpose. This is why high-priority and low-confidence tickets are routed to a human.

## Example

```bash
python cli.py "I was charged twice for my subscription this month, please refund"
```

```json
{
  "category": "billing",
  "priority": "low",
  "confidence": 0.963,
  "needs_human_review": false,
  "articles": [
    {"id": "KB04", "title": "Charged twice for a subscription", "score": 0.299},
    {"id": "KB05", "title": "Request a refund", "score": 0.196}
  ],
  "reply": "Thanks for contacting us. Duplicate charges are usually a temporary bank authorisation ...",
  "reply_source": "template"
}
```

Add `--show-prompt` to print the exact prompt that would be sent to the LLM.

## Tech Stack
Python 3 · scikit-learn (TF-IDF, Logistic Regression, cosine similarity) · pandas · joblib · pytest · GitHub Actions

## Project Structure
```
ticket_ai/
  data_gen.py     synthetic labelled tickets (templates, typos, 4% label noise)
  preprocess.py   text cleaning (lower-case, punctuation, order-number token)
  classifier.py   training, evaluation (accuracy, F1, confusion matrix), save/load
  retriever.py    TF-IDF knowledge-base search with category boost
  prompts.py      prompt library (draft_reply, summarise_ticket)
  assistant.py    end-to-end triage + optional LLM call with offline fallback
data/
  tickets.csv           1,000 synthetic tickets
  knowledge_base.json   15 help-centre articles
reports/metrics.md      evaluation report written by train.py
tests/                  24 pytest tests
train.py · cli.py
```

## How to Run
```bash
pip install -r requirements.txt
python train.py          # trains both models and writes reports/metrics.md
python cli.py "my order #12345 has not been delivered"
pytest -q                # 24 tests
```

### Optional: use a real LLM
Set these environment variables to any OpenAI-compatible chat endpoint:
```bash
export LLM_API_URL="https://.../v1/chat/completions"
export LLM_API_KEY="your-key"
export LLM_MODEL="model-name"
```
If the variables are not set, or the API call fails, the assistant falls back to a template reply built from the top article. The tests never call an external API (the LLM is mocked).

## What the Tests Cover
- Data generator is reproducible and covers every category
- Text cleaning, including non-text input
- Category model accuracy and F1 above 0.85; priority model beats the majority-class baseline
- Correct predictions on new, hand-written tickets
- Model save / load round trip
- Retrieval returns the right article, and nothing for unrelated text
- Prompt templates include the ticket and the "use only these articles" rule
- Assistant uses the LLM reply when available, falls back when the API errors, and flags high-priority tickets for review

## Notes
- All ticket data is **synthetic**; no real customer data is used.
- The LLM prompt tells the model to answer only from the retrieved articles and not to invent refunds, policies or dates, to reduce hallucinated answers.

## Possible Next Steps
- Replace TF-IDF retrieval with sentence embeddings and a vector store
- Try a transformer model (for example DistilBERT) for classification
- Add a small FastAPI endpoint and a Streamlit demo
