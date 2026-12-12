"""Section 10 of the pre-final report: live local AI run (facts from reports/results/live_ollama/)."""
import io

import pymupdf

CSS = """
body{font-family:sans-serif;font-size:9.6pt;color:#333;line-height:1.35}
h1{font-family:serif;font-size:17pt;color:#1a1a1a;margin:0 0 5pt 0;font-weight:normal}
h2{font-size:11.5pt;color:#1a1a1a;margin:9pt 0 4pt 0}
p{margin:0 0 5pt 0}
"""


def table(head, rows, widths):
    """Return a table spec: drawn by hand so borders and widths are exact."""
    return ("table", head, rows, widths)


# Each page is a list of HTML strings and table specs, drawn top to bottom.
PAGES = [
    [
        "<h1>10. Trying the AI live (Dec 2, 2026)</h1>"
        "<p>Our 200 notes were written by rules, so we wanted to see what a real AI model would do. We ran two free "
        "models on our own laptop with Ollama (CPU only) and asked for 6 notes on 5 patients. All five are adults from "
        "the top of the \"High need + gap risk\" group. We ran each note once and did not tune the prompt. <b>None of "
        "the AI notes was good enough to use. Our checker passed 1 of 5, and a separate audit passed 0 of 5.</b></p>",
        "<h2>10.1 What we did</h2>",
        table(["Step", "What happened"], [
            ["1. Choose", "We took the 5 highest-risk patients from the top priority group"],
            ["2. Look up", "The AI asked for one patient's scores, reasons and approved actions through the agent's "
                           "tools"],
            ["3. Write", "The AI wrote the note in a fixed format; our program filled in the scores and priority group"],
            ["4. Check", "Our checker tested the note; if it was rejected, the AI got one chance to fix it"],
            ["5. Fall back", "If the AI couldn't finish, the rule-based writer wrote the note (we don't count this as a live note)"],
            ["6. Audit", "A separate AI agent compared each note with the patient's data; no clinician reviewed them"],
        ], [85, 420]),
        "<h2>10.2 What we got</h2>",
        table(["Note", "Model", "Patient", "Time", "Tool calls*", "Written by", "Checker", "Audit"], [
            ["1", "llama3.2", "1", "295 s", "8", "Live AI", "Failed", "Failed"],
            ["2", "granite3.3:8b", "1", "1,229 s", "0", "Rule writer", "Failed**", "Fallback"],
            ["3", "llama3.2", "2", "738 s", "10", "Live AI", "Failed", "Failed"],
            ["4", "llama3.2", "3", "624 s", "10", "Live AI", "Failed", "Failed"],
            ["5", "llama3.2", "4", "991 s", "10", "Live AI", "Passed", "<b>Failed</b>"],
            ["6", "llama3.2", "5", "538 s", "8", "Live AI", "Failed", "Failed"],
        ], [38, 88, 50, 58, 70, 75, 63, 63]),
        "<p>* Includes calls our program refused. ** A false alarm: the \"12\" it flagged came from our own fallback message.</p>"
        "<p>Not everything was wrong. In the five AI notes, every reason listed was real, with the right value and "
        "direction, and the urgency was right. The audit found no diagnosis, no prescribing and no claim of certainty.</p>",
    ],
    [
        "<h2>10.3 What the AI wrote and why it failed</h2>",
        table(["Note", "AI answer (exact words)", "Why it failed"], [
            ["1", "\"Refer to social services for assistance with medical costs\" (action \"2\")",
             "Invented action, not on the approved list. Required priority action missing. Only 1 of 5 care-gap "
             "reasons and 0 of 5 needs-care reasons listed."],
            ["2", "No AI answer",
             "Granite used all 12 steps with no recorded tool call, so the rule writer wrote the note."],
            ["3", "\"Main needs-care drivers: office visits, usual source of care.\"",
             "Usual source of care is not one of this patient's main reasons. The caveat that reasons are not causes "
             "is missing. The needs-care reasons list is empty."],
            ["4", "\"The needs-care outputs were unavailable.\"",
             "False: the score was available (0.9982), and the note's own summary gives it. Required caveats are "
             "missing. Only 1 of 5 care-gap reasons listed."],
            ["5", "\"15% of patients in this priority group are flagged for a care-gap.\"",
             "False: 15% is the overall flag rate; everyone in this group is flagged. Required caveats are missing. "
             "The checker missed both problems."],
            ["6", "\"Consider a high-risk patient with a high need for care\" (action \"1\")",
             "Invented action that no one can act on. It also says care-gap reasons are \"not targets for action\", "
             "which reverses our rule."],
        ], [38, 205, 262]),
        "<h2>10.4 Why it happened and what we will fix</h2>",
        table(["Cause", "Evidence", "Planned fix (version 2)"], [
            ["Wrong tool requests", "Notes 1, 6: no patient ID, so the approved actions were refused. Notes 3 to 5: "
             "reasons sent as text, so only the priority action came back",
             "Fetch the data in code and send it all at once"],
            ["Weak control in our code", "A refused tool call still counted as done", "Count only successful calls"],
            ["Checker too loose", "Missed the false 15% claim, missing caveats and the false \"unavailable\" claim",
             "Check required caveats, skipped reasons and false claims"],
            ["Checker too strict", "False alarms on 65 (notes 3, 4), 12 (note 2) and list numbers (note 6)",
             "Ignore list numbers, rule names and system messages"],
            ["Small models on a laptop", "Likely, not proven: instructions were often not followed",
             "Ask the AI to write only the summary"],
        ], [110, 225, 170]),
        "<h2>10.5 What this means</h2>"
        "<p>We would not use notes from these models yet. Part of the problem was the models, but part of it was ours: "
        "our code and our checker both had gaps we had not seen before this run. Until that is fixed, we keep the 200 "
        "rule-based notes, which passed the checker and are a separate result. The prediction models are not affected "
        "(AUROC 0.876 and 0.818).</p>"
        "<p>This was a small test: 6 runs, 5 high-risk patients, one run each, and Granite only once. We can't turn it "
        "into a success rate or say which model is better. The notes and the audit are in reports/results/live_ollama/ "
        "(live_results.md and independent_audit.md).</p>",
    ],
]


def _html(page, html, x0, y, x1):
    """Draw HTML at y and return the new y."""
    box = pymupdf.Rect(x0, y, x1, page.rect.height - 50)
    spare, scale = page.insert_htmlbox(box, f"<body>{html}</body>", css=CSS, scale_low=1)
    if spare < 0:
        raise RuntimeError("section text does not fit the page")
    return box.y1 - spare


def _table(page, head, rows, widths, x0, y):
    pad = 4
    for k, row in enumerate([head] + rows):
        cells = [f"<b>{c}</b>" if k == 0 else c for c in row]
        rects, height = [], 0
        for c, w in zip(cells, widths):        # measure on a scratch page
            scratch = pymupdf.open().new_page(width=page.rect.width, height=page.rect.height)
            r = pymupdf.Rect(0, 0, w - 2 * pad, 400)
            spare, _ = scratch.insert_htmlbox(r, f"<body>{c}</body>", css=CSS + "body{font-size:8.8pt}", scale_low=1)
            height = max(height, 400 - spare)
        height += 2 * pad - 1
        x = x0
        for c, w in zip(cells, widths):
            r = pymupdf.Rect(x, y, x + w, y + height)
            page.draw_rect(r, color=(0.85, 0.85, 0.83), fill=(0.941, 0.937, 0.925) if k == 0 else None, width=0.6)
            page.insert_htmlbox(r + (pad, pad - 1, -pad, 30), f"<body>{c}</body>",
                                css=CSS + "body{font-size:8.8pt}", scale_low=1)
            x += w
        y += height
    return y + 6


def live_pages(w, h):
    """Return a pymupdf document with the section's pages."""
    doc = pymupdf.open()
    for blocks in PAGES:
        page = doc.new_page(width=w, height=h)
        y = 54
        for b in blocks:
            y = _table(page, *b[1:], 54, y) if isinstance(b, tuple) else _html(page, b, 54, y, w - 54)
    return doc
