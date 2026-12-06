"""Monitoring page for the classifier service. Reads the same request log the API writes.

Run it with:  streamlit run dashboard.py
"""

from __future__ import annotations

import html
import os
import random
import tempfile
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st
from fastapi.testclient import TestClient

import drift
import logstore
import simulate
from classifier import DocumentClassifier
from service import create_app

ROOT = Path(__file__).parent
API_URL = os.environ.get("DOC_API_URL", "http://127.0.0.1:8000")
SAMPLES = ROOT / "samples"
MAX_BATCH = 200

LOGO_SVG = (
    "<svg width='30' height='30' viewBox='0 0 32 32' fill='none' xmlns='http://www.w3.org/2000/svg'>"
    "<defs><linearGradient id='lg' x1='6' y1='4' x2='26' y2='28' gradientUnits='userSpaceOnUse'>"
    "<stop stop-color='#FF9A5C'/><stop offset='1' stop-color='#F2440C'/></linearGradient></defs>"
    "<rect x='4.5' y='5' width='23' height='22' rx='4' stroke='url(#lg)' stroke-width='1.7'/>"
    "<path d='M9 20l4-5 3.5 3L23 10' stroke='#D8D8DC' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)


def load_css() -> None:
    css = (ROOT / "styles.css").read_text(encoding="utf-8") + "\n" + (ROOT / "dash.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def moving_average(values: list[float], size: int = 8) -> list[float]:
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - size + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def confidence_chart(df: pd.DataFrame) -> str:
    """Line chart of average confidence as requests come in, with the Other cutoff marked."""
    if len(df) < 2:
        return "<p class='helper'>The chart appears once a couple of requests have come in.</p>"
    values = moving_average(df["confidence"].tolist())
    w, h, pad_l, pad_r, pad_t, pad_b = 640, 220, 38, 10, 12, 22
    x = lambda i: pad_l + (w - pad_l - pad_r) * i / (len(values) - 1)  # noqa: E731
    y = lambda v: pad_t + (h - pad_t - pad_b) * (1 - v)  # noqa: E731
    line = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    area = f"{pad_l},{y(0):.1f} {line} {x(len(values) - 1):.1f},{y(0):.1f}"
    grid = "".join(
        f"<line x1='{pad_l}' x2='{w - pad_r}' y1='{y(t):.1f}' y2='{y(t):.1f}' stroke='rgba(255,255,255,0.07)'/>"
        f"<text x='{pad_l - 8}' y='{y(t) + 4:.1f}' text-anchor='end' class='ax'>{int(t * 100)}%</text>"
        for t in (0, 0.25, 0.5, 0.75, 1)
    )
    cutoff = (
        f"<line x1='{pad_l}' x2='{w - pad_r}' y1='{y(0.5):.1f}' y2='{y(0.5):.1f}' stroke='#F7C52B' "
        f"stroke-dasharray='4 4' stroke-opacity='0.7'/>"
    )
    return (
        f"<svg viewBox='0 0 {w} {h}' width='100%' role='img' aria-label='Average confidence over time'>"
        "<defs><linearGradient id='fill' x1='0' y1='0' x2='0' y2='1'>"
        "<stop offset='0' stop-color='#FF5A1F' stop-opacity='0.35'/><stop offset='1' stop-color='#FF5A1F' stop-opacity='0'/>"
        "</linearGradient></defs>"
        f"{grid}{cutoff}<polygon points='{area}' fill='url(#fill)'/>"
        f"<polyline points='{line}' fill='none' stroke='#FF7A3D' stroke-width='2.2' stroke-linejoin='round'/>"
        "</svg>"
        "<p class='helper'>Smoothed over 8 requests. The dashed line is the 50% cutoff below which a document is called Other.</p>"
    )


def label_bars(df: pd.DataFrame) -> str:
    counts = df["label"].value_counts()
    total = int(counts.sum())
    rows = []
    for i, (label, n) in enumerate(counts.items()):
        pct = n / total
        fill = "top" if i == 0 else "second" if i == 1 else "hatch"
        rows.append(
            f"<div class='bar-row'><span class='bar-label'>{html.escape(str(label))}</span>"
            f"<div class='bar-track'><div class='bar-fill {fill}' style='width:{pct * 100:.0f}%'></div></div>"
            f"<span class='bar-pct'>{pct:.0%}</span></div>"
        )
    return f"<div class='bars'>{''.join(rows)}</div>"


def alert_cards(alerts: list[drift.Alert]) -> str:
    cards = []
    for a in alerts:
        kind = "warn" if a.level == "warn" else "ok"
        cards.append(
            f"<div class='mon-alert {kind}'><i></i><div><b>{html.escape(a.title)}</b>"
            f"<span>{html.escape(a.detail)}</span></div></div>"
        )
    return "".join(cards)


@st.cache_resource
def load_model() -> DocumentClassifier:
    return DocumentClassifier.load()


def api_headers() -> dict:
    key = os.environ.get("API_KEY")
    return {"x-api-key": key} if key else {}


def api_is_up() -> bool:
    try:
        return httpx.get(f"{API_URL}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def connect():
    """Find the API. Use the one that is already running, or start a private copy inside this page.

    Returns the client, the log database it writes to, and a short description for the status badge.
    """
    if api_is_up():
        client = httpx.Client(base_url=API_URL, headers=api_headers(), timeout=30)
        return client, logstore.DEFAULT_DB, "API running"
    if "embedded" not in st.session_state:
        db = Path(tempfile.mkdtemp()) / "requests.db"
        client = TestClient(create_app(model=load_model(), db=db, api_key=""))
        client.__enter__()
        st.session_state["embedded"] = (client, db)
    client, db = st.session_state["embedded"]
    return client, db, "API running inside this page"


def sample_files() -> dict[str, str]:
    if not SAMPLES.exists():
        return {}
    return {p.stem.replace("_", " "): p.read_text(encoding="utf-8") for p in sorted(SAMPLES.glob("*.txt"))}


def explain_error(err: Exception) -> str:
    if isinstance(err, httpx.HTTPStatusError):
        code = err.response.status_code
        if code == 422:
            return "The text needs to be at least 20 characters."
        if code in (401, 403):
            return "The API rejected the key."
        return f"The API returned an error ({code})."
    return f"Could not reach the API on {API_URL}. Is it running?"


def send_one(client, text: str) -> None:
    try:
        reply = client.post("/classify", json={"text": text})
        reply.raise_for_status()
        st.session_state["last_result"], st.session_state["last_error"] = reply.json(), None
    except httpx.HTTPError as err:
        st.session_state["last_result"], st.session_state["last_error"] = None, explain_error(err)


def send_batch(client, count: int, unfamiliar: bool) -> None:
    texts = simulate.make_batch(count, unfamiliar, random.Random())
    bar = st.progress(0, text=f"Sending {count} documents")
    try:
        for i, text in enumerate(texts, start=1):
            client.post("/classify", json={"text": text}).raise_for_status()
            bar.progress(i / count, text=f"Sent {i} of {count}")
    except httpx.HTTPError as err:
        st.session_state["last_error"] = explain_error(err)
    bar.empty()


def use_quick_amount() -> None:
    picked = st.session_state.get("qty_pick")
    if picked:
        st.session_state["qty"] = picked
        st.session_state["qty_pick"] = None


def single_panel(client) -> None:
    samples = sample_files()
    with st.container(key="mon_try"):
        st.markdown("<p class='eyebrow'><i style='background:#5EE6A0'></i>Send one document</p>", unsafe_allow_html=True)
        names = ["Write my own"] + list(samples)
        choice = st.selectbox("Start from", names, key="try_pick", label_visibility="collapsed")
        if st.session_state.get("_last_pick") != choice:
            st.session_state["try_text"] = samples.get(choice, "")
            st.session_state["_last_pick"] = choice
        st.text_area("Document text", key="try_text", height=130, placeholder="Paste a document here, at least 20 characters.")
        if st.button("Send", type="primary", icon=":material/send:", key="try_send"):
            send_one(client, st.session_state.get("try_text", ""))
            st.rerun()

        err, res = st.session_state.get("last_error"), st.session_state.get("last_result")
        if err:
            st.markdown(f"<p class='helper'>{html.escape(err)}</p>", unsafe_allow_html=True)
        elif res:
            extra = " &middot; ".join(html.escape(x) for x in (res["parties"][:2] + res["dates"][:1] + res["amounts"][:1]))
            tag = "Uncertain" if res["uncertain"] else "Confident"
            st.markdown(
                f"<div class='mon-result'><b>{html.escape(res['label'])}</b>"
                f"<span>{res['confidence']:.0%} &middot; {tag} &middot; {res['latency_ms']:.1f} ms</span>"
                f"<span>{extra}</span></div>",
                unsafe_allow_html=True,
            )


def batch_panel(client) -> None:
    with st.container(key="mon_batch"):
        st.markdown("<p class='eyebrow'><i style='background:#F7C52B'></i>Send a batch</p>", unsafe_allow_html=True)
        st.session_state.setdefault("qty", 40)
        st.pills("Quick amount", [10, 20, 40, 60, 100], key="qty_pick", on_change=use_quick_amount, label_visibility="collapsed")
        st.number_input("How many documents", min_value=1, max_value=MAX_BATCH, step=5, key="qty")
        kind = st.radio("Type of traffic", ["Normal documents", "Unfamiliar documents"], key="traffic", horizontal=True)
        st.markdown(
            "<p class='helper'>Unfamiliar documents are things like recipes and match reports. "
            "Send about 60 of them after some normal ones to see the warning.</p>" if kind == "Unfamiliar documents" else
            "<p class='helper'>Contracts, NDAs, invoices and court filings, each cut to a different length.</p>",
            unsafe_allow_html=True,
        )
        if st.button("Send batch", type="primary", icon=":material/stack:", key="batch_send"):
            send_batch(client, int(st.session_state["qty"]), kind == "Unfamiliar documents")
            st.rerun()


def monitor(db: Path) -> None:
    """Everything that reads the log. Wrapped in a fragment so it can refresh on its own."""
    df = logstore.load(db)
    if df.empty:
        st.markdown(
            "<div class='empty'><div class='empty-mark'></div><div class='empty-title'>No requests yet</div>"
            "<div class='empty-sub'>Send a document or a batch above and the numbers will appear here.</div></div>",
            unsafe_allow_html=True,
        )
        return

    st.markdown(alert_cards(drift.check(df)), unsafe_allow_html=True)

    s = logstore.summary(db)
    cols = st.columns(4)
    cols[0].metric("Requests", s["requests"])
    cols[1].metric("Average confidence", f"{s['avg_confidence']:.0%}")
    cols[2].metric("Fell into Other", f"{s['uncertain_rate']:.0%}")
    cols[3].metric("Latency, 95th percentile", f"{s['latency_p95_ms']:.0f} ms")

    left, right = st.columns([1.6, 1], gap="medium")
    with left:
        with st.container(key="mon_chart"):
            st.markdown("<p class='eyebrow'><i style='background:#FF7A3D'></i>Confidence over time</p>", unsafe_allow_html=True)
            st.markdown(confidence_chart(df), unsafe_allow_html=True)
    with right:
        with st.container(key="mon_mix"):
            st.markdown("<p class='eyebrow'><i style='background:#F7C52B'></i>What is coming in</p>", unsafe_allow_html=True)
            st.markdown(label_bars(df), unsafe_allow_html=True)

    st.markdown("<p class='eyebrow' style='margin-top:1.6rem'>Latest requests</p>", unsafe_allow_html=True)
    latest = df.tail(15).iloc[::-1].copy()
    latest["confidence"] = (latest["confidence"] * 100).round(0).astype(int).astype(str) + "%"
    latest["uncertain"] = latest["uncertain"].map({1: "yes", 0: "no"})
    latest = latest.rename(columns={"created_at": "Time (UTC)", "label": "Type", "confidence": "Confidence",
                                    "uncertain": "Uncertain", "chars": "Characters", "latency_ms": "Latency (ms)"})
    st.dataframe(latest.drop(columns=["id"]), hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="Classifier service", page_icon=":material/monitoring:", layout="wide")
    load_css()
    client, db, status_text = connect()

    st.markdown(
        f"<div class='mon-brand'>{LOGO_SVG}<div><div class='brand-name'>Document classifier API</div>"
        f"<div class='brand-sub'>service monitor</div></div>"
        f"<span class='mon-pill up'><i></i>{status_text}</span></div>"
        "<p class='page-eyebrow'>Monitoring</p><h1 class='page-title'>What the service is seeing</h1>"
        "<p class='page-sub'>Requests, confidence and speed, with a warning when the traffic starts to look different.</p>",
        unsafe_allow_html=True,
    )

    controls = st.columns([1, 1, 1.4, 4])
    with controls[0]:
        st.button("Refresh", icon=":material/refresh:")
    with controls[1]:
        with st.popover("Clear log", icon=":material/delete_sweep:"):
            st.markdown("This deletes every logged request.")
            if st.button("Yes, clear it", key="confirm_clear"):
                logstore.clear(db)
                st.rerun()
    with controls[2]:
        live = st.toggle("Live updates", value=False, help="Reloads the numbers every 3 seconds.")

    left, right = st.columns([1.5, 1], gap="medium")
    with left:
        single_panel(client)
    with right:
        batch_panel(client)

    section = st.fragment(run_every=3 if live else None)(monitor)
    section(db)


if __name__ == "__main__":
    main()
