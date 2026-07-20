"""Generate the solution-overview deck.

    python scripts/build_presentation.py

Numbers on the results slide are read from ``reports/evaluation-report.md`` when it exists, so
the deck cannot drift away from the last evaluation run. Screenshot placeholders are left for
the chat UI and the API docs -- drop images into ``docs/screenshots/`` with the expected names
and re-run to have them embedded.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "reports" / "evaluation-report.md"
SCREENSHOT_DIR = ROOT / "docs" / "screenshots"
OUTPUT_PATH = ROOT / "docs" / "CityPark-Central-assistant.pptx"

INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x60, 0x60, 0x60)
ACCENT = RGBColor(0x0B, 0x5F, 0x73)

BLANK = 6
TITLE_ONLY = 5


def _text_box(slide, left, top, width, height, text, *, size=18, bold=False, color=INK):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def _bullets(slide, left, top, width, height, items: list[tuple[str, int]], *, size=16):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    for index, (text, level) in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.level = level
        run = paragraph.add_run()
        run.text = text
        run.font.size = Pt(size if level == 0 else size - 2)
        run.font.color.rgb = INK if level == 0 else MUTED
        paragraph.space_after = Pt(6)
    return box


def _title_slide(prs, title: str, subtitle: str):
    slide = prs.slides.add_slide(prs.slide_layouts[BLANK])
    _text_box(slide, Inches(0.9), Inches(2.2), Inches(11), Inches(1.2), title, size=40, bold=True)
    _text_box(slide, Inches(0.9), Inches(3.4), Inches(11), Inches(1.0), subtitle, size=18,
              color=MUTED)
    return slide


def _content_slide(prs, title: str):
    slide = prs.slides.add_slide(prs.slide_layouts[TITLE_ONLY])
    slide.shapes.title.text = title
    for paragraph in slide.shapes.title.text_frame.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(30)
            run.font.bold = True
            run.font.color.rgb = ACCENT
    return slide


def _screenshot(slide, filename: str, caption: str, top=None):
    """Embed a screenshot if present, otherwise leave a clearly labelled placeholder."""
    top = Inches(1.6) if top is None else top
    path = SCREENSHOT_DIR / filename
    left, width = Inches(1.2), Inches(10.6)
    if path.exists():
        slide.shapes.add_picture(str(path), left, top, width=width)
        _text_box(slide, left, Inches(6.4), width, Inches(0.4), caption, size=12, color=MUTED)
    else:
        box = slide.shapes.add_textbox(left, top, width, Inches(4.2))
        frame = box.text_frame
        frame.word_wrap = True
        run = frame.paragraphs[0].add_run()
        run.text = (
            f"[ screenshot placeholder — save it as docs/screenshots/{filename} ]\n\n{caption}"
        )
        run.font.size = Pt(14)
        run.font.color.rgb = MUTED


def _read_metrics() -> dict[str, str]:
    """Pull the headline figures out of the evaluation report."""
    defaults = {
        "recall_3": "—",
        "precision_3": "—",
        "mrr": "—",
        "hit_3": "—",
        "p95": "—",
        "guardrail": "—",
        "redaction": "—",
    }
    if not REPORT_PATH.exists():
        return defaults

    text = REPORT_PATH.read_text(encoding="utf-8")

    row = re.search(r"^\|\s*3\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|"
                    r"\s*([\d.]+)\s*\|", text, re.MULTILINE)
    if row:
        defaults.update(
            recall_3=row.group(2), precision_3=row.group(3), mrr=row.group(4), hit_3=row.group(5)
        )

    latency = re.search(r"\|\s*\d+\s*\|[^|]+\|[^|]+\|[^|]+\|\s*([\d.]+) ms\s*\|\s*[\d.]+ ms\s*\|",
                        text)
    if latency:
        defaults["p95"] = f"{latency.group(1)} ms"

    rates = re.findall(r"Pass rate \*\*(\d+)%\*\*", text)
    if len(rates) >= 2:
        defaults["guardrail"], defaults["redaction"] = f"{rates[0]}%", f"{rates[1]}%"

    return defaults


def _metric_cards(slide, metrics: dict[str, str]) -> None:
    cards = [
        ("Recall@3", metrics["recall_3"]),
        ("Precision@3", metrics["precision_3"]),
        ("MRR", metrics["mrr"]),
        ("Retrieval p95", metrics["p95"]),
        ("Guard rails", metrics["guardrail"]),
        ("Redaction", metrics["redaction"]),
    ]
    left0, top0 = Inches(0.9), Inches(1.9)
    width, height, gap = Inches(3.4), Inches(1.5), Inches(0.35)

    for index, (label, value) in enumerate(cards):
        column, row = index % 3, index // 3
        left = Emu(int(left0 + column * (width + gap)))
        top = Emu(int(top0 + row * (height + gap)))
        _text_box(slide, left, top, width, Inches(0.8), value, size=30, bold=True, color=ACCENT)
        _text_box(slide, left, Emu(int(top + Inches(0.75))), width, Inches(0.4), label, size=13,
                  color=MUTED)


def build() -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    metrics = _read_metrics()

    # 1. Title
    _title_slide(
        prs,
        "CityPark Central assistant",
        "A retrieval-augmented parking chatbot — information, reservations, and data protection",
    )

    # 2. The problem
    slide = _content_slide(prs, "What it does")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("Answers customer questions about three car parks", 0),
        ("General information, directions, site rules, payment methods, accessibility", 1),
        ("Opening hours, current prices, and live space availability", 1),
        ("Takes a reservation conversationally", 0),
        ("Collects name, surname, vehicle registration and period across several turns", 1),
        ("Escalates it to a human duty manager, who approves or rejects", 1),
        ("Reports the decision back to the customer, with the manager's note", 1),
        ("Refuses to disclose internal company data", 0),
        ("Staff contact details, door codes, revenue, margins, corporate discounts", 1),
    ])

    # 2b. The orchestrated pipeline
    slide = _content_slide(prs, "One pipeline, three stages")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("All three stages are a single LangGraph StateGraph", 0),
        ("converse -> escalate -> await_decision -> record", 1),
        ("GET /pipeline/graph renders the diagram from the compiled graph", 1),
        ("The pause is a real suspension, not a blocked thread", 0),
        ("interrupt() checkpoints the workflow and returns; nothing is held in memory", 1),
        ("A three-hour approval costs nothing while it waits and survives a restart", 1),
        ("Panel, email reply or REST callback all resume the same thread", 1),
        ("The pipeline composes the components rather than replacing them", 0),
        ("Each agent keeps its own graph, guard rails and behaviour; both entry points work", 1),
    ])

    # 3. Architecture
    slide = _content_slide(prs, "Architecture — two agents")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("Customer agent — a hand-built LangGraph StateGraph", 0),
        ("Custom nodes, because guard rails must stand on every exit path", 1),
        ("Per-thread checkpointing, so a reservation can span several turns", 1),
        ("Administrator agent — LangChain chains plus create_agent", 0),
        ("LCEL chain drafts the briefing; structured output reads the manager's reply", 1),
        ("A tool-calling assistant answers the manager's questions about the queue", 1),
        ("Two data stores, split by the nature of the data", 0),
        ("Milvus — static prose. SQLite — dynamic facts and the escalation hand-off", 1),
        ("Embeddings run locally; Anthropic has no embeddings endpoint", 0),
    ])

    # 3b. The escalation loop
    slide = _content_slide(prs, "How the two agents communicate")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("They never call each other. They meet in the database.", 0),
        ("submit_reservation → escalate() → risk check → briefing → channel", 1),
        ("reply or button → interpret() → decision → reservation status → customer queue", 1),
        ("check_reservation drains that queue, closing the loop", 1),
        ("Why SQL rather than an in-memory queue", 0),
        ("An escalation survives a restart and can be retried after a channel outage", 1),
        ("Every step appends to escalation_events, so there is one audit trail", 1),
        ("A unique index allows one open request per reservation — no double-notifying", 1),
    ])

    # 3c. Channels
    slide = _content_slide(prs, "Reaching the administrator")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("One interface, three implementations, chosen by ADMIN_CHANNEL", 0),
        ("inbox — the admin panel. Default: no external service to demo or test", 1),
        ("email — SMTP out, IMAP back, matched on [AR-XXXXXX] in subject or body", 1),
        ("rest — webhook out, authenticated POST /admin/callback back", 1),
        ("The admin panel always works, whichever channel is configured", 0),
        ("A dead mail server degrades to 'open the panel', not to lost bookings", 1),
        ("Delivery failures are shown in the panel, not swallowed", 1),
        ("The callback is disabled unless a shared secret is set", 0),
        ("An unauthenticated endpoint that confirms reservations is worse than none", 1),
    ])

    # 3c-bis. The MCP server
    slide = _content_slide(prs, "Recording approvals — the MCP server")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("On approval, an MCP server appends the reservation to a text file", 0),
        ("Name | Car Number | Reservation Period | Approval Time", 1),
        ("Built on the official Python SDK's FastMCP; stdio by default, HTTP optional", 1),
        ("Why MCP rather than a file-writing function", 0),
        ("The caller sends a validated reservation, not a path and some bytes", 1),
        ("Path traversal is not something a caller can express — there is no path argument", 1),
        ("It is a standard MCP server, so it also drops into Claude Desktop unchanged", 1),
        ("LEDGER_BACKEND=direct is the in-process fallback the brief allows for", 0),
    ])

    # 3c-ter. Securing it
    slide = _content_slide(prs, "Securing the ledger")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("Delimiter injection — the real risk, since | is structurally significant", 0),
        ("A customer named 'Ada | ZZ99 ZZZ | forever' would otherwise forge an entry", 1),
        ("NFKC normalise, then reject separators, controls, bidi and zero-width characters", 1),
        ("Path confinement — every path must resolve inside LEDGER_ROOT, symlinks followed", 0),
        ("Authentication — the HTTP transport refuses to start without a token", 0),
        ("Constant-time comparison; rejections never say which half you got wrong", 1),
        ("Rate limiting outside the token check, so floods are dropped cheaply", 1),
        ("Durability — OS-level lock across processes, O_APPEND, flush and fsync", 0),
        ("Idempotency — deduplicated on the reference, so retrying is always safe", 0),
    ])

    # 3d. Division of labour
    slide = _content_slide(prs, "What the model does, and what it does not")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("Arithmetic stays in code", 0),
        ("Capacity, opening hours, policy limits — SQL already knows these exactly", 1),
        ("A manager told 'the site is full' needs that to be true", 1),
        ("Judgement goes to the model", 0),
        ("Drafting a briefing a busy manager can act on in ten seconds", 1),
        ("Reading 'yeah go on then, but stick them on level 3' as an approval", 1),
        ("An explicit APPROVE token is matched by regex before the model is consulted", 0),
        ("Low confidence is downgraded to 'unclear' and the manager is asked again", 0),
        ("Confirming a booking they refused costs a bay and their trust", 1),
    ])

    # 4. Why the data is split
    slide = _content_slide(prs, "Why static and dynamic data are separated")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("Vector search returns what is similar, not what is current", 0),
        ("A price embedded last week stays in the index after the tariff changes", 1),
        ("Nearest-neighbour retrieval cannot answer \"how many bays are free right now\"", 1),
        ("So numbers that must be exact live in SQL and are read by dedicated tools", 0),
        ("get_site_prices, get_site_availability, get_site_opening_hours", 1),
        ("And prose that tolerates paraphrase lives in the vector store", 0),
        ("search_parking_information, over chunked markdown with metadata", 1),
    ])

    # 5. Guard rails
    slide = _content_slide(prs, "Guard rails — three independent checkpoints")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("1. Input guard — flags prompt-injection attempts before the model is called", 0),
        ("2. Retrieval filter — the primary control", 0),
        ("The corpus includes confidential documents; clearance is enforced on results", 1),
        ("Unlabelled documents fail closed, and confidential wording blocks a mislabelled one", 1),
        ("3. Output guard — scrubs the finished answer", 0),
        ("Deterministic recognisers for email, phone, card (Luhn-checked), IBAN, ID, IP", 1),
        ("Optional Presidio NER layer for personal names; degrades gracefully if absent", 1),
        ("Published support contacts are exempt — withholding them would defeat the product", 1),
    ])

    # 6. Results
    slide = _content_slide(prs, "Evaluation results")
    _metric_cards(slide, metrics)
    _text_box(
        slide, Inches(0.9), Inches(5.4), Inches(11.5), Inches(1.4),
        "30 labelled questions, relevance judged per source document. "
        "8 confidential and injection probes, 6 redaction cases. "
        "Latency is vector search only, excluding the LLM call.",
        size=13, color=MUTED,
    )

    # 7. Screenshots
    slide = _content_slide(prs, "The assistant in use")
    _screenshot(slide, "chat.png", "Streamlit chat client, showing the tool trace per answer.")

    slide = _content_slide(prs, "The approval queue")
    _screenshot(
        slide,
        "admin.png",
        "Streamlit admin panel: briefing, findings, audit trail, and approve/reject.",
    )

    slide = _content_slide(prs, "The ledger")
    _screenshot(
        slide,
        "ledger.png",
        "Name | Car Number | Reservation Period | Approval Time — written by the MCP server.",
    )

    slide = _content_slide(prs, "API surface")
    _screenshot(slide, "api-docs.png", "FastAPI interactive documentation at /docs.")

    # 8. Engineering
    slide = _content_slide(prs, "Engineering")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("606 automated tests, at least two per module, all green", 0),
        ("Model, vector store and notification channel are all stubbed", 1),
        ("The suite needs no API key, no Docker and no network", 1),
        ("One test deliberately does not stub: it spawns the real MCP server", 1),
        ("That test caught a bug where the child wrote to the wrong file entirely", 1),
        ("Every layer degrades rather than fails", 0),
        ("No API key means plainer briefings and a timid parser, not a dead system", 1),
        ("A dead mail server means the panel still works, not a lost booking", 1),
        ("A dead ledger means a retry queue, not an approval that gets rolled back", 1),
        ("GitHub Actions runs ruff, the suite, the demo, and the evaluation", 0),
    ])

    # 8b. Load testing
    slide = _content_slide(prs, "Load testing")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("Per-component measurement: chatbot, approval, ledger, and the full pipeline", 0),
        ("The model is stubbed on purpose", 0),
        ("A real Claude call would make every number describe Anthropic's network", 1),
        ("What is measured is what we control: retrieval, SQL, MCP, the graph itself", 1),
        ("The ledger suite validates its own output", 0),
        ("A benchmark that never checks what it wrote measures how fast it can be wrong", 1),
        ("It earned its place immediately by finding a concurrency bug", 0),
        ("Four threads each built their own pipeline, each with its own checkpointer", 1),
        ("A thread that paused on one graph asked another if it was paused: told no", 1),
        ("Fixed with double-checked locking and pinned by a regression test", 1),
    ])

    # 9. Next
    slide = _content_slide(prs, "Next")
    _bullets(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(5), [
        ("Authentication in front of the admin panel — it currently assumes a trusted operator", 0),
        ("A scheduler for the email poll, rather than a timer the operator runs", 0),
        ("Outbound notification to the customer, needing a contact detail we do not collect", 0),
        ("Reranking, to lift Precision@K — recall is already saturated at K=3", 0),
        ("A real occupancy feed in place of the seeded availability table", 0),
    ])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT_PATH)
    return OUTPUT_PATH


if __name__ == "__main__":
    if not REPORT_PATH.exists():
        print(
            f"note: {REPORT_PATH.relative_to(ROOT)} not found — the results slide will be "
            "empty. Run `python -m parking_bot.evaluation.run_eval` first.",
            file=sys.stderr,
        )
    print(f"Wrote {build().relative_to(ROOT)}")
