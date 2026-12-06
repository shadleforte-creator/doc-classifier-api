"""Send some traffic to the running API so the dashboard has something to show.

    python simulate.py --n 80              normal traffic, taken from the samples folder
    python simulate.py --n 60 --drift      mostly unrelated text, to trigger the alerts
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import httpx

SAMPLES = Path(__file__).parent / "samples"

UNRELATED = [
    "Preheat the oven to 200 degrees. Mix the flour, butter and sugar until crumbly, then press into a tin and bake for twenty minutes.",
    "The match went to extra time after both sides missed clear chances. The home team finally scored in the 112th minute from a corner.",
    "Hi team, a quick reminder that the office is closed on Friday. Please move any meetings and let me know if you need anything covered.",
    "Our hiking trip covered about fourteen kilometres. We started at the lake, climbed through the forest and had lunch near the ridge.",
    "I have been using this laptop for two months now. The battery lasts all day and the keyboard is comfortable, but the speakers are weak.",
    "The museum opens at nine and the first hour is usually quiet. Tickets can be bought online and children under six get in for free.",
]


def sample_texts(drift: bool) -> list[str]:
    if drift:
        return UNRELATED
    files = [p for p in SAMPLES.glob("*.txt") if not p.name.startswith("Other")]
    return [p.read_text(encoding="utf-8") for p in files]


def make_batch(n: int, drift: bool, rng: random.Random) -> list[str]:
    """Pick n documents, each cut to a random length so no two requests look the same."""
    texts = sample_texts(drift)
    batch = []
    for _ in range(n):
        text = rng.choice(texts)
        batch.append(text[: max(200, int(len(text) * rng.uniform(0.4, 1.0)))])
    return batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--drift", action="store_true")
    args = ap.parse_args()

    texts = sample_texts(args.drift)
    if not texts:
        raise SystemExit("No sample documents found. Copy the samples folder next to this file.")
    headers = {"x-api-key": os.environ["API_KEY"]} if os.environ.get("API_KEY") else {}
    rng = random.Random(7)

    batch = iter(make_batch(args.n, args.drift, rng))
    sent = 0
    with httpx.Client(base_url=args.url, headers=headers, timeout=30) as client:
        for _ in range(args.n):
            reply = client.post("/classify", json={"text": next(batch)})
            reply.raise_for_status()
            sent += 1
    print(f"Sent {sent} requests to {args.url}")


if __name__ == "__main__":
    main()
