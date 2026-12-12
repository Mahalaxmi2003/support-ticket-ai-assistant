"""Triage a ticket from the command line.

Example:
    python cli.py "I was charged twice for my plan this month, please refund"
"""

import argparse
import json
from pathlib import Path

from ticket_ai.assistant import SupportAssistant
from ticket_ai.classifier import TicketClassifier
from ticket_ai.retriever import KnowledgeBaseRetriever

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="AI triage for a support ticket")
    parser.add_argument("ticket", help="ticket text")
    parser.add_argument("--show-prompt", action="store_true", help="also print the LLM prompt")
    args = parser.parse_args()

    models = ROOT / "models"
    if not (models / "category_model.joblib").exists():
        raise SystemExit("Models not found. Run: python train.py")

    assistant = SupportAssistant(
        TicketClassifier.load(models),
        KnowledgeBaseRetriever.from_json(ROOT / "data" / "knowledge_base.json"),
    )
    result = assistant.triage(args.ticket).to_dict()
    if not args.show_prompt:
        result.pop("prompt")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
