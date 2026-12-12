import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ticket_ai.classifier import TicketClassifier, train_and_evaluate  # noqa: E402
from ticket_ai.data_gen import generate  # noqa: E402
from ticket_ai.retriever import KnowledgeBaseRetriever  # noqa: E402


@pytest.fixture(scope="session")
def tickets_df():
    return pd.DataFrame(generate(n=800, seed=7))


@pytest.fixture(scope="session")
def trained(tickets_df):
    cat_model, cat_result = train_and_evaluate(tickets_df, "category")
    pri_model, pri_result = train_and_evaluate(tickets_df, "priority")
    return TicketClassifier(cat_model, pri_model), cat_result, pri_result


@pytest.fixture(scope="session")
def retriever():
    return KnowledgeBaseRetriever.from_json(ROOT / "data" / "knowledge_base.json")
