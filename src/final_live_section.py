"""Final report: page 2 ("What changed since the pre-final") and Section 11 (live AI version 2 and the full run).

Every number comes from reports/results/live_ollama_v2/ and reports/results/live_ollama_v2_all/ (see the notes there).
Section 10 (version 1) is reused from prefinal_live_section.py with small wording changes.
"""
import copy

import pymupdf

from prefinal_live_section import PAGES as V1_PAGES, _html, _table, table

CHANGES = [
    ("Where this report stands",
     "Sections 1 to 9 are the same as in the pre-final report. The models did not change, so the AUROC is still "
     "0.876 for needs care and 0.818 for the care gap. Section 10 is the first live AI test from the pre-final. "
     "Section 11 is new: it covers everything we did with the live AI after that."),
    ("1. We rebuilt the live AI (version 2)",
     "In the first test the AI made up actions and wrote things that were not true. So we changed the job. Now our "
     "code looks up each patient's facts and fills in the scores, reasons, actions and warnings. The AI, llama3.2 "
     "running free on our own laptop, writes only a three-sentence summary from the facts we give it, and a stricter "
     "checker tests every sentence. We wrote the pass rule down first and ran 10 patients once: 9 of 10 notes passed "
     "the checker and two separate audits."),
    ("2. We ran it on the whole review list",
     "We then ran it for all 2,243 flagged adults on the review list, plus 2,474 people from the \"Needs care, low "
     "gap risk\" group as an extra test. On the review list, 2,096 notes (93.4%) were written by the AI and passed "
     "the checker. When the AI failed, the note was written by our rules and labelled that way. Two AI auditors "
     "checked the same 40 random AI notes and found no wrong numbers, reasons or made-up facts."),
    ("3. We put the live notes in the dashboard",
     "The Patient detail page now has a tab for the live AI note next to the rule-based note. A label shows whether "
     "the AI note passed, was replaced by the rule-based note, or was blocked. We also added buttons at the top to "
     "move between pages. All 112 tests pass."),
    ("What is still open",
     "No clinician has read the notes; both auditors were AI agents. The AI summaries only mention reasons that raise "
     "a score. We did not run the remaining 10,655 people, who are not on the review list."),
]


def v1_pages():
    """Section 10 from the pre-final, reworded where version 2 has since happened."""
    pages = copy.deepcopy(V1_PAGES)
    swaps = [
        ("<h1>10. Trying the AI live (Dec 2, 2026)</h1>", "<h1>10. First live AI test, version 1 (Dec 2, 2026)</h1>"),
        ("10.4 Why it happened and what we will fix", "10.4 Why it happened and what we changed"),
        ("Planned fix (version 2)", "What we planned (Section 11 shows what we did)"),
        ("We would not use notes from these models yet.", "We would not use notes written this way."),
        ("Until that is fixed, we keep the 200 rule-based notes, which passed the checker and are a separate result.",
         "That is why we built version 2 (Section 11). The 200 rule-based notes are a separate result."),
    ]
    out = []
    for blocks in pages:
        new = []
        for b in blocks:
            if isinstance(b, tuple):
                kind, head, rows, widths = b
                head = [next((n for o, n in swaps if c == o), c) for c in head]
                new.append((kind, head, rows, widths))
            else:
                for o, n in swaps:
                    b = b.replace(o, n)
                new.append(b)
        out.append(new)
    return out


V2_PAGES = [
    [
        "<h1>11. Live AI, version 2, and the full run (Dec 2 to 4, 2026)</h1>"
        "<p>After the first test we changed how the AI is used, tested it on 10 patients, and then ran it on everyone on "
        "the review list. <b>9 of the 10 test notes passed. On the full review list, 93.4% of patients got an AI note "
        "that passed our checker, and an audit of 40 random AI notes found no factual errors.</b> The AI now does a "
        "much smaller job than in version 1, so this shows that a tightly controlled AI can write correct summaries, "
        "not that it can reason on its own.</p>",
        "<h2>11.1 What we changed</h2>",
        table(["Problem in version 1", "What version 2 does"], [
            ["The AI asked for data the wrong way", "Our code looks up all of the patient's facts with the same tools "
             "and hands them over at once"],
            ["The AI made up actions", "Our code fills in the actions, reasons, urgency and warnings; the AI writes "
             "none of them"],
            ["The AI wrote things that were not true", "The AI writes only three sentences: the scores, the reasons "
             "that raise the care-gap score, and the reasons that raise the needs-care score. It may only copy facts "
             "from the list we give it"],
            ["The checker missed mistakes", "New checks on every sentence: right numbers for the right model, right "
             "group and flag, facts copied word for word, no extra words, no actions or diagnoses"],
            ["Our code counted refused requests as done", "Fixed, along with a bug that read a list as text"],
            ["A bad AI note could slip through", "If the AI still fails after 3 tries, the rule-based note is used "
             "and labelled. A rejected AI note is never shown as the final note"],
        ], [170, 335]),
        "<h2>11.2 Test on 10 patients (one run each)</h2>"
        "<p>Before running anything, we wrote down the test patients, the pass rule and our target (at least 8 of "
        "10). The patients were the 10 highest-risk people in the top priority group: the same 5 as in version 1 and "
        "5 new ones. We tuned our changes on other patients, never on these 10, but the version 1 mistakes on the first 5 did shape the design.</p>",
        table(["", "Version 1", "Version 2"], [
            ["Patients", "5", "10"],
            ["Notes written by the AI", "5 of 6 tries", "10 of 10"],
            ["Passed our checker", "1 of 5", "9 of 10 (8 on the first try)"],
            ["Passed the separate audits", "0 of 5", "9 of 10, with both auditors"],
            ["Time per note", "5 to 20 minutes", "17 to 64 seconds"],
        ], [170, 160, 175]),
        "<p>The one failure was patient 2. The AI said the needs-care score was raised by two cost problems, \"Could "
        "not afford needed prescription medicines\" and \"Delayed getting prescription medicines\". Those come from "
        "the other model's list. The checker caught it on all three tries, so the note was blocked.</p>",
    ],
    [
        "<h2>11.3 The full run</h2>"
        "<p>We ran the AI on our laptop from Dec 2 to Dec 4. Each person got one run, and failures were kept. We "
        "stopped once the review list was done, partway through the third group. The people left are not flagged for "
        "review, and they would have taken about three more days.</p>",
        table(["Group", "People", "AI note passed the checker", "Rule-based note used instead"], [
            ["High need + gap risk", "1,667", "1,549 (92.9%)", "118"],
            ["Gap risk only", "576", "547 (95.0%)", "29"],
            ["<b>Review list (both groups)</b>", "<b>2,243</b>", "<b>2,096 (93.4%)</b>", "<b>147</b>"],
            ["Needs care, low gap risk (extra)", "2,474 of 8,006", "2,257 (91.2%)", "217"],
            ["Low priority", "not run", "-", "-"],
        ], [175, 90, 140, 100]),
        "<p>The 10 test patients from 11.2 are counted separately; with them, all 1,677 people in the top group have a "
        "live note. In 353 of the 364 rule-based notes, the AI's last try added words "
        "that were not in the facts. No note ended in an error.</p>",
        "<h2>11.4 Audit of 40 random AI notes</h2>"
        "<p>We picked 40 AI notes at random from the review list (30 from the top group and 10 from \"Gap risk "
        "only\") and wrote down the rule before anyone looked. Two AI auditors each checked the same 40 against the "
        "patients' data, without seeing each other's work.</p>",
        table(["Rule", "Auditor A", "Auditor B"], [
            ["Our written rule: every statement true, nothing made up", "40 of 40", "40 of 40"],
            ["Stricter: the summary must not leave out strong reasons that lower the score", "not used", "34 of 40"],
            ["Stricter: the note must show every useful action", "33 of 40", "27 of 40 (with both stricter rules)"],
        ], [255, 105, 145]),
        "<p>Both auditors found every percentage, model, group, flag and reason correct in all 40 notes. Nothing was "
        "made up. If we multiply the checker rate by the strictest summary result (93.4% x 85%), about 79% of review-"
        "list patients would get a note that is fully good.</p>",
    ],
    [
        "<h2>11.5 Weak points</h2>",
        table(["Weak point", "How often (audit of 40)", "Cause"], [
            ["The summary only mentions reasons that raise a score", "33 of 40", "Our design: the AI only sees those "
             "reasons. The full list, with reasons that lower the score, is still in the note"],
            ["\"100% chance\" for scores like 0.998", "10 of 40", "Correct rounding, but it sounds certain"],
            ["A useful action is missing", "7 of 40", "Our code shows at most 4 actions, and the checker does not "
             "check this"],
            ["\"Gap risk only\" notes don't say the person is unlikely to need care", "10 of 10 in that group",
             "The three-sentence format has no place for it"],
            ["Some reasons look odd to a clinician, e.g. good mental health raising care-gap risk", "a few",
             "That is what the model learned; the AI repeats it"],
        ], [190, 105, 210]),
        "<h2>11.6 What this means</h2>"
        "<p>Version 2 works for what it is: a small, free AI on a laptop can turn checked facts into a short summary, "
        "and when it gets something wrong, the checker blocks it. It is not proof that an AI can decide anything about "
        "a patient. Our code makes the decisions, and the AI mostly copies. The test was small (10 patients), the audit "
        "was a sample (40 notes), and both auditors were AI agents, not clinicians. The next step is to have clinicians "
        "read a sample and to let the summary mention reasons that lower a score too.</p>"
        "<p><b>Where to see it.</b> In the dashboard, open Patient detail and choose the \"Live AI note (llama3.2)\" "
        "tab. Patient 2461213101 shows a blocked AI note. All the notes and audits are in reports/results/"
        "live_ollama_v2/ (the 10-patient test) and reports/results/live_ollama_v2_all/ (the full run, AUDIT_RESULT.md).</p>",
        table(["Task", "Command"], [
            ["Write one live note (needs Ollama, about 20 to 60 s)", "python src/live_agent_v2.py --ranks 11 --dev"],
            ["Continue the full run (stop with a STOP file)", "python src/live_agent_v2_all.py"],
            ["Open the dashboard", "streamlit run app/streamlit_app.py"],
            ["Run the tests (112)", "python -m pytest tests -q"],
        ], [235, 270]),
    ],
]


def change_page(doc, w, h):
    pg = doc.new_page(width=w, height=h)
    m, y = 54, 64
    pg.insert_text((m, y), "What changed since the pre-final report", fontsize=18, fontname="hebo",
                   color=(0.05, 0.15, 0.35))
    y += 14
    pg.draw_line((m, y), (w - m, y), color=(0.75, 0.78, 0.85), width=0.8)
    y += 16
    for head, body in CHANGES:
        pg.insert_text((m, y + 10), head, fontsize=11.5, fontname="hebo", color=(0.1, 0.1, 0.1))
        y += 16
        box = pymupdf.Rect(m, y, w - m, y + 130)
        spare = pg.insert_textbox(box, body, fontsize=10.5, fontname="helv", color=(0.2, 0.2, 0.2), lineheight=1.35)
        if spare < 0:
            raise RuntimeError(f"page 2 block does not fit: {head}")
        y += 130 - spare + 12
    if y > h - 50:
        raise RuntimeError("page 2 overflows")


def draw(pages, w, h):
    doc = pymupdf.open()
    for blocks in pages:
        page = doc.new_page(width=w, height=h)
        y = 54
        for b in blocks:
            y = _table(page, *b[1:], 54, y) if isinstance(b, tuple) else _html(page, b, 54, y, w - 54)
        if y > h - 50:
            raise RuntimeError(f"page overflows: {str(blocks[0])[:60]}")
    return doc


def final_pages(w, h):
    """(page-2 document, Section 10 + 11 document)."""
    p2 = pymupdf.open()
    change_page(p2, w, h)
    return p2, draw(v1_pages() + V2_PAGES, w, h)
