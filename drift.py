"""Simple health checks on the request log.

The idea is to compare the most recent traffic with what came before it. If documents
start looking different from what the model was trained on, confidence drops and more
documents fall into Other, which shows up here before anyone complains.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

WINDOW = 30            # how many recent requests count as "now"
MIN_BEFORE = 30        # how many earlier requests we need to compare against
CONFIDENCE_DROP = 0.10
UNCERTAIN_RISE = 0.15
SLOW_P95_MS = 500.0


@dataclass
class Alert:
    level: str   # "warn" or "ok"
    title: str
    detail: str


def _other(df: pd.DataFrame) -> pd.Series:
    """True for requests that ended up as Other, either by label or because the model was unsure."""
    flagged = df["uncertain"].astype(bool)
    if "label" in df:
        flagged = flagged | (df["label"] == "Other")
    return flagged


def check(df: pd.DataFrame, window: int = WINDOW) -> list[Alert]:
    """Look at the log and say what, if anything, needs attention."""
    if len(df) < window + MIN_BEFORE:
        need = window + MIN_BEFORE
        return [Alert("ok", "Collecting data", f"{len(df)} of {need} requests so far. Checks start after that.")]

    now, before = df.tail(window), df.iloc[: -window]
    alerts: list[Alert] = []

    drop = before["confidence"].mean() - now["confidence"].mean()
    if drop >= CONFIDENCE_DROP:
        alerts.append(Alert(
            "warn", "Confidence is dropping",
            f"Average confidence fell from {before['confidence'].mean():.0%} to {now['confidence'].mean():.0%} "
            f"over the last {window} requests. The documents may be changing.",
        ))

    now_other, before_other = _other(now), _other(before)
    rise = now_other.mean() - before_other.mean()
    if rise >= UNCERTAIN_RISE:
        alerts.append(Alert(
            "warn", "More documents fall into Other",
            f"{now_other.mean():.0%} of recent requests ended up as Other, up from {before_other.mean():.0%}.",
        ))

    p95 = now["latency_ms"].quantile(0.95)
    if p95 > SLOW_P95_MS:
        alerts.append(Alert("warn", "Responses are slow", f"95th percentile latency is {p95:.0f} ms."))

    return alerts or [Alert("ok", "All clear", "Confidence, Other rate and latency look normal.")]
