import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classifier import DocumentClassifier, build_pipeline  # noqa: E402

DOCS = {
    "Contract": "This agreement is made between the parties. The supplier shall deliver services and the client shall pay fees under these terms and conditions.",
    "NDA": "The receiving party shall keep all confidential information secret and shall not disclose it. This non disclosure agreement protects trade secrets.",
    "Invoice": "Invoice number total amount due subtotal tax payment terms net thirty bill to quantity unit price balance due.",
    "Court Filing": "In the district court the plaintiff files this motion against the defendant. The court is asked to grant relief. Case number docket judge hearing.",
    "Other": "Preheat the oven and mix the flour. The team won the match last night and the weather looks good for the weekend trip.",
}


@pytest.fixture(scope="session")
def model() -> DocumentClassifier:
    texts, labels = [], []
    for label, base in DOCS.items():
        for i in range(8):
            texts.append(f"{base} variant {i} {base.split()[i]}")
            labels.append(label)
    return DocumentClassifier(build_pipeline().fit(texts, labels))
