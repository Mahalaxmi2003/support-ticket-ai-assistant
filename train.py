"""Generate data (if missing), train both models, save them and write a metrics report."""

from pathlib import Path

import pandas as pd

from ticket_ai.classifier import TicketClassifier, train_and_evaluate, write_report
from ticket_ai.data_gen import generate, save_csv

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "tickets.csv"
MODELS = ROOT / "models"
REPORT = ROOT / "reports" / "metrics.md"


def main() -> None:
    if not DATA.exists():
        save_csv(generate(), DATA)
    df = pd.read_csv(DATA)
    print(f"Loaded {len(df)} tickets")

    cat_model, cat_result = train_and_evaluate(df, "category")
    pri_model, pri_result = train_and_evaluate(df, "priority")

    TicketClassifier(cat_model, pri_model).save(MODELS)
    write_report([cat_result, pri_result], REPORT)

    for r in (cat_result, pri_result):
        print(f"{r.target:9s} accuracy={r.accuracy:.3f} macro_f1={r.macro_f1:.3f}")
    print(f"Models saved to {MODELS}, report written to {REPORT}")


if __name__ == "__main__":
    main()
