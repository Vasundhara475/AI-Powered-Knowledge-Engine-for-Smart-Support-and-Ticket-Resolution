import re
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

from rag import run_rag_query  # keep if you need answer retrieval
from classify_strict import classify_ticket_strict, _normalize_label  # strict classifier + alias fallback

PILOT_CSV_DEFAULT = r"D:\AI-Powered-Knowledge-Engine-for-Smart-Support-and-Ticket-Resolution\myenv\tickets_pilot.csv"



CATEGORY_SET = [
    "Product Info",
    "Availability",
    "Return/Refund",
    "Order & Shipping",
    "Feature Request",
]
_ALIAS_PATTERNS = [
    # Return/Refund
    (re.compile(r"\b(return|returns|refund|refunds|refunded|exchange|exchanges)\b", re.I), "Return/Refund"),
    
    # Order & Shipping
    (re.compile(r"\b(ship|ships|shipping|deliver|delivers|delivery|international|same[- ]day|tracking|ETA|dispatch|shipment|arrive|arrival|courier|package|postage|send|sent)\b", re.I), "Order & Shipping"),
    
    # Availability
    (re.compile(r"\b(availability|available|in stock|stock|size(?:\s*\d+)?|size available)\b", re.I), "Availability"),
    
    # Feature Request
    (re.compile(r"\b(request|feature|features|add|tassel|tassels|waterproof|vegan|memory foam|suede|higher heel|more colors|more colour|brown|red|color|colour|custom|change|upgrade|modify|alternative|different color|different colour|size modification|material change|personalize|personalised|enhancement)\b", re.I), "Feature Request"),
    
    # Product Info catch-alls
    (re.compile(r"\b(material|fabric|heel|sole|lining|design|closure)\b", re.I), "Product Info"),
]
# validate.py
import re

def get_category_from_context(context_list):
    """
    Determines ticket category from a list of context strings using _ALIAS_PATTERNS.
    Fallbacks to "General" if no match is found.
    """
    text = " ".join(context_list).lower()  # Combine all context strings

    for pattern, category in _ALIAS_PATTERNS:
        if pattern.search(text):
            return category

    return "General"


def normalize_label(text: str) -> str:
    return _normalize_label(text)

def validate_with_pilot(dataset_path=PILOT_CSV_DEFAULT, samples=5, temperature=0.7, fast=False):
    """
    fast=True -> use only alias/semantic classifier (no LLM calls, much faster)
    """
    df = pd.read_csv(dataset_path)
    if not {"Query", "ticket_category"}.issubset(df.columns):
        raise ValueError("Pilot CSV must have 'Query' and 'ticket_category' columns.")

    y_true, y_pred = [], []
    total = len(df)
    print(f"⏳ Processing {total} queries... (fast={fast})")

    for i, row in enumerate(df.itertuples(index=False), 1):
        query = str(getattr(row, "Query"))
        expected_cat = str(getattr(row, "ticket_category"))

        if fast:
            pred_cat = normalize_label(query)  # fast local classifier
        else:
            # LLM few-shot voting
            raw_pred = classify_ticket_strict(query, samples=samples, temperature=temperature)
            pred_cat = normalize_label(raw_pred)

        y_true.append(normalize_label(expected_cat))
        y_pred.append(pred_cat)

        if i % 5 == 0:
            print(f"Processed {i}/{total} queries")

    labels = list(CATEGORY_SET)
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    # Per-class accuracy
    per_class = []
    for cat in labels:
        idx = [j for j, yt in enumerate(y_true) if yt == cat]
        correct = sum(1 for j in idx if y_pred[j] == cat) if idx else 0
        per_class.append((cat, correct / len(idx) if idx else 0.0))

    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_class": per_class,
        "labels": labels,
    }

if __name__ == "__main__":
    # Example usage: fast=False for LLM voting, fast=True for quick alias-only validation
    results = validate_with_pilot(samples=5, temperature=0.7, fast=True)
    print("\n📊 Validation Results:")
    print(f"Overall Accuracy:  {results['accuracy']:.2%}")
    print(f"Precision:         {results['precision']:.2%}")
    print(f"Recall:            {results['recall']:.2%}")
    print(f"F1 Score:          {results['f1']:.2%}")
    print("\n📌 Per-class Accuracy:")
    for cat, acc in results["per_class"]:
        print(f"{cat}: {acc:.2%}")
