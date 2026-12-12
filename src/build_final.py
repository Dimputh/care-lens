"""Build the FINAL package: report PDF + presentation PPTX, in FINAL/.

    python src/build_final.py

* Report = PRE-FINAL report (14 pages) retitled "Final Report": new page 2 "What changed since the pre-final report",
  Section 10 kept (first live test, reworded where version 2 has since happened), new Section 11 (version 2, the full
  live run, the audit, the dashboard). Sections 1-9 unchanged apart from two stale facts (the agent card and the test
  count). Text: src/final_live_section.py.
* Slides = PRE-FINAL "updated" deck (18 slides): title, slides 13-18 and their speaker notes updated to the same facts.
"""
from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pymupdf
from pptx import Presentation

from final_live_section import final_pages

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "PRE-FINAL"
OUT = ROOT / "FINAL"
SRC_PDF = PRE / "1 - CARE-Lens Pre-Final Report.pdf"
SRC_PPT = PRE / "2 - CARE-Lens Pre-Final Presentation - updated.pptx"
GREY = (0.45, 0.45, 0.45)
LIVE_SHOT = ROOT / "reports" / "results" / "live_ollama_v2_all" / "dashboard_live_ai_tab.png"   # 1130 x 706 crop


def _swap(page, old, new, size, font="helv", color=(0.2, 0.2, 0.2), dy=None, buf=None):
    hits = page.search_for(old)
    if not hits:
        raise RuntimeError(f"not found on page {page.number + 1}: {old}")
    for r in hits:
        page.add_redact_annot(r, fill=(1, 1, 1))
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    if buf:                                               # reuse the document's own font so the text blends in
        page.insert_font(fontname=font, fontbuffer=buf)
    for r in hits:
        page.insert_text((r.x0, r.y1 - (dy if dy is not None else size * 0.24)), new, fontsize=size, fontname=font,
                         color=color)


def build_report(dst: Path):
    doc = pymupdf.open(SRC_PDF)
    w, h = doc[0].rect.width, doc[0].rect.height
    ink = (0x1f / 255, 0x1e / 255, 0x1d / 255)

    # stale facts in Sections 1-9, written in the report's own body font
    xref = next(f[0] for f in doc[2].get_fonts(full=True) if "AnthropicSansPrint-Regul" in f[3])
    body = dict(font="anth", buf=doc.extract_font(xref)[3])
    _swap(doc[2], "200 of 200 offline notes verified; delivered in", "200 of 200 rule-based notes verified; live AI",
          11.28, color=ink, dy=3.4, **body)
    _swap(doc[2], "offline mode; live mode needs only an API key", "notes for the review list (Section 11)",
          11.28, color=ink, dy=3.4, **body)
    _swap(doc[2], "minutes; 100 tests pass", "minutes; 112 tests pass", 11.28, color=ink, dy=3.4, **body)
    mono = next(f[0] for f in doc[11].get_fonts(full=True) if "AnthropicMonoPrint" in f[3])
    pg, old, new = doc[11], "python src/build_final_deck.py", "python src/build_final.py"
    r = pg.search_for(old)[0]
    bg = next(d["rect"] for d in pg.get_drawings() if d["rect"].contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)) and d["rect"].height < 20)
    pg.add_redact_annot(bg, fill=(1, 1, 1))              # remove the old code chip (text and grey background)
    pg.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
    mfont = pymupdf.Font(fontbuffer=doc.extract_font(mono)[3])
    tw = mfont.text_length(new, fontsize=10.15)
    pg.draw_rect(pymupdf.Rect(bg.x0, bg.y0, r.x0 + tw + (r.x0 - bg.x0), bg.y1), color=None,
                 fill=(0.9529, 0.9451, 0.9255), radius=0.15)
    pg.insert_font(fontname="mono", fontbuffer=doc.extract_font(mono)[3])
    pg.insert_text((r.x0, r.y1 - 3.0), new, fontsize=10.15, fontname="mono", color=ink)
    _swap(doc[11], "Run the tests (100)", "Run the tests (112)", 11.28, color=ink, dy=3.4, **body)

    # title and running header
    for page in doc:
        for r in page.search_for("CARE-Lens Pre-Final Report"):
            if r.y0 > 700:
                continue                                  # old footers of pages 2, 13, 14: those pages are replaced
            big = r.height > 20
            page.add_redact_annot(r, fill=(1, 1, 1))
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
            size = 24 if big else 6
            page.insert_text((r.x0, r.y1 - (8 if big else 1.6)), "CARE-Lens Final Report", fontsize=size,
                             fontname="hebo" if big else "helv",
                             color=ink if big else (0x6b / 255, 0x6b / 255, 0x6b / 255))

    # replace page 2 and Section 10 (old pages 13-14)
    doc.delete_pages([1, 12, 13])
    p2, live = final_pages(w, h)
    doc.insert_pdf(p2, start_at=1)
    first_new = len(doc)
    doc.insert_pdf(live)
    n = len(doc)

    for i, page in enumerate(doc, 1):
        old = [f"Page {k} of 14" for k in range(1, 15)]
        hit = False
        for t in old:
            rs = [r for r in page.search_for(t) if r.y0 > 700]
            if rs:
                hit = True
                page.add_redact_annot(rs[0], fill=(1, 1, 1))
                page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
                x = 575 - pymupdf.get_text_length(f"Page {i} of {n}", fontname="helv", fontsize=8)
                page.insert_text((x, rs[0].y1 - 2), f"Page {i} of {n}", fontsize=8, fontname="helv", color=GREY)
                break
        if not hit:                                       # new pages: same footer as Section 10 in the pre-final
            page.insert_text((54, h - 36), "CARE-Lens Final Report", fontsize=8, fontname="helv", color=GREY)
            page.insert_text((w - 54 - 60, h - 36), f"Page {i} of {n}", fontsize=8, fontname="helv", color=GREY)
    doc.save(dst, garbage=3, deflate=True)
    return n, first_new


# ----------------------------------------------------------------------------- slides
TEXT = {
    # slide 1
    "Pre-Final Review  ·  UMBC Data Science Capstone  ·  December 2026":
        "Final Presentation  ·  UMBC Data Science Capstone  ·  December 2026",
    # slide 13
    "a rule-based writer (no paid AI key); a local AI model was tried too":
        "a rule-based writer, or a free AI model on our laptop (next slide)",
    # slide 15
    "both scores, last year's answers, the reasons and the checked AI note":
        "both scores, last year's answers, the reasons, and the live AI note next to the rule-based note",
    # slide 16
    "Live AI notes are not reliable yet": "Live AI summaries are one-sided",
    "none of 5 passed our audit (slide 14)": "they only name reasons that raise a score",
    "use the rule-based notes; fix and rerun for the final": "the full list of reasons stays in the note; a person reviews it",
    # slide 17
    "What We Added Since Progress Report 2": "What We Added Since the Pre-Final",
    "1. Wrote up the full evaluation": "1. Rebuilt the live AI",
    "What happens if a clinic calls the top 5% up to 30%": "Our code gathers each patient's facts",
    "Calibration (slope 1.02), Brier and US-weighted scores": "The AI writes only a 3-sentence summary",
    "Fairness by insurance, race, income, sex and age": "A stricter checker, up to 3 tries",
    "What it can't do": "Test on 10 patients: 9 passed",
    "2. Tried a free local AI": "2. Ran it on the review list",
    "Ollama runs on our own computer, no paid key": "All 2,243 flagged adults, on our laptop",
    "It asks for one patient's data, then writes a note": "93.4% got an AI note that passed",
    "The same checker tests it and gives one retry": "The rest got a labelled rule-based note",
    "Ran it live on 5 patients: none of the 5 notes passed our audit (slide 14)":
        "2 auditors, 40 random notes: no factual errors",
    "3. Made it easy to check": "3. Put it in the dashboard",
    "17-step pipeline (Nov 11 rerun: 13 steps, same numbers)": "A live AI tab next to the rule-based note",
    "Excel file: one row per person, 15,382 people": "Green = passed, orange = rule-based, red = blocked",
    "Showcase folder with reports, results and code": "Page buttons at the top of every page",
    "Results summary printed after each run": "112 tests pass",
    "The models did not change: AUROC stays 0.876 (needs care) and 0.818 (care gap). Some of these analyses were run "
    "in October and are now reported in full.":
        "The models did not change: AUROC stays 0.876 (needs care) and 0.818 (care gap). Both auditors were AI agents, "
        "not clinicians.",
    # slide 18
    "rule-based notes: all 200 passed the checker; live AI: not yet":
        "yes, with checks: 93.4% of the review list got an AI note that passed; no errors found in 40",
    "Fix the live AI setup and rerun the same 5 patients": "Have clinicians read a sample of the AI notes",
    "Add population-weighted results": "Let the AI also name reasons that lower a score",
}

SLIDE14 = {
    "title": "Live AI Notes: Version 2 Works",
    "sub": "Free llama3.2 on our own laptop (Ollama). Our code gathers the facts; the AI writes a 3-sentence summary.",
    "rows": [
        ["Run", "People", "AI wrote", "Passed checker", "Passed audit", "What we learned"],
        ["Version 1 (Dec 2)", "5", "5 of 6 tries", "1 of 5", "0 of 5", "made up actions and false claims"],
        ["Version 2 test", "10", "10 of 10", "9 of 10", "9 of 10", "the one mistake was caught and blocked"],
        ["Review list (Dec 2–4)", "2,243", "all", "2,096 (93.4%)", "40 of 40 sampled", "no factual errors in the sample"],
        ["Extra group (not flagged)", "2,474", "all", "2,257 (91.2%)", "not audited", "works outside the review list too"],
    ],
    "box": ["What we took from this",
            "Give the AI a small, checked job and it does it well. When it gets something wrong, the checker blocks the "
            "note and the rule-based note is used instead. Weak spot: the summary only names reasons that raise a "
            "score. The auditors were AI agents, not clinicians."],
}

NOTES = {
    1: None,   # handled by replace below
    13: "For each flagged patient, we write a short review note. The writer can only look things up through a few "
        "tools: the patient's scores, reasons, history and a list of approved actions. Then a checker compares every "
        "reason, number and action with the data. All 200 rule-based notes passed. We also planted one mistake per "
        "note to test the checker, and it caught 17 of 19 kinds of mistakes. These 200 came from our rule-based "
        "writer. On the next slide I'll show what happened when we let a real AI write.",
    14: "We don't have a paid AI key, so we used a free model, llama3.2, on our own laptop. Our first try, for the "
        "pre-final, didn't work: the AI made up actions and said things that weren't true. So we gave it a much "
        "smaller job. Now our code looks up the facts and fills in the scores, reasons and actions, and the AI only "
        "writes a three-sentence summary from those facts. We wrote the pass rule down first and tested 10 patients "
        "once. 9 of 10 passed. The one that failed mixed up the two models' reasons, and the checker blocked it. Then "
        "we ran it on all 2,243 people on the review list. 93.4% got an AI note that passed. The rest got the "
        "rule-based note, clearly labelled. Two AI auditors checked 40 random notes and found no wrong facts. If "
        "asked: the AI mostly copies facts, our code does the deciding, and no clinician has read the notes yet.",
    15: "This is the dashboard, built in Streamlit. The review queue ranks everyone by risk and shows both scores and "
        "the priority group. Click a patient and you get both scores, their answers from last year, the reasons "
        "behind each score, and two tabs: the live AI note and the rule-based note. The label on the AI note shows "
        "whether it passed. I'll show this live now.",
    16: "We want to be clear about what this can't do. We see care people used, not care they needed. It's survey "
        "data, not medical records. Both outcome years overlap COVID, though results held across panels. The care-gap "
        "score leans on last year's gap, so it's weaker for new cases. It doesn't work well for children. And the AI "
        "summaries only mention reasons that raise a score, so a person still reads the whole note.",
    17: "Since the pre-final we did three things. First, we rebuilt the live AI. Our code now gathers the facts, the "
        "AI writes only a short summary, and a stricter checker tests it. In a test on 10 patients, 9 passed. Second, "
        "we ran it on the whole review list, 2,243 flagged adults. 93.4% got an AI note that passed, and the rest got "
        "a labelled rule-based note. Two auditors checked 40 random notes and found no factual errors. Third, we put "
        "the live notes in the dashboard, next to the rule-based ones. The models didn't change: 0.876 and 0.818.",
    18: "To wrap up. Last year's answers predict who will need care well, 0.876, and who will put off care over cost "
        "fairly well, 0.818. Reviewing the top 15% catches more than half of future gaps. Patients' own answers "
        "matter most, and doctor communication added nothing. And a small free AI can write the notes, as long as our "
        "code gives it the facts and a checker tests every sentence. Next, we'd have clinicians read a sample of the "
        "notes and look at children separately. Thank you, and we're happy to take questions.",
}


def _paras(shape):
    if shape.shape_type == 6:
        for s in shape.shapes:
            yield from _paras(s)
    if getattr(shape, "has_table", False) and shape.has_table:
        for row in shape.table.rows:
            for cell in row.cells:
                yield from cell.text_frame.paragraphs
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        yield from shape.text_frame.paragraphs


def _set(para, text):
    para.runs[0].text = text
    for r in para.runs[1:]:
        r.text = ""


def build_slides(dst: Path):
    p = Presentation(SRC_PPT)
    used = set()
    for slide in p.slides:
        for shape in slide.shapes:
            for para in _paras(shape):
                old = "".join(r.text for r in para.runs).strip()
                if old in TEXT and para.runs:
                    _set(para, TEXT[old])
                    used.add(old)
    missing = [k for k in TEXT if k not in used]
    if missing:
        raise RuntimeError("wording not found: " + " | ".join(missing))

    s14 = p.slides[13]
    sh = {s.shape_id: s for s in s14.shapes}
    _set(sh[2].text_frame.paragraphs[0], SLIDE14["title"])
    _set(sh[41].text_frame.paragraphs[0], SLIDE14["sub"])
    tbl = sh[42].table
    tr = tbl._tbl.tr_lst
    for extra in tr[len(SLIDE14["rows"]):]:               # 7 rows -> 5
        tbl._tbl.remove(extra)
    for r, vals in enumerate(SLIDE14["rows"]):
        for c, v in enumerate(vals):
            _set(tbl.cell(r, c).text_frame.paragraphs[0], v)
    for col, inch in zip(tbl.columns, (1.9, 0.75, 1.0, 1.35, 1.45, 2.55)):   # 9 inches, the table's width
        col.width = int(inch * 914400)
    sh[43].top = 3840480                                  # close the gap under the shorter table
    box = sh[43].text_frame.paragraphs
    for para, v in zip(box, SLIDE14["box"]):
        _set(para, v)

    # slide 15: new dashboard picture (Patient detail, Live AI note tab), same place and size as the old one
    s15 = p.slides[14]
    old = next(s for s in s15.shapes if s.name == "Picture 4")
    new = s15.shapes.add_picture(str(LIVE_SHOT), old.left, old.top, old.width, old.height)
    old._element.addprevious(new._element)
    old._element.getparent().remove(old._element)
    cap = next(s for s in s15.shapes if s.name == "TextBox 5")
    _set(cap.text_frame.paragraphs[0], "One patient: the live AI note, labelled \"passed checks\"")

    n1 = p.slides[0].notes_slide.notes_text_frame
    n1.text = n1.text.replace("our pre-final review", "our final presentation")
    for i, txt in NOTES.items():
        if txt:
            p.slides[i - 1].notes_slide.notes_text_frame.text = txt
    p.save(dst)


def main():
    OUT.mkdir(exist_ok=True)
    n, first = build_report(OUT / "1 - CARE-Lens Final Report.pdf")
    print(f"report: {n} pages (Sections 10-11 from page {first + 1})")
    try:
        build_slides(OUT / "2 - CARE-Lens Final Presentation.pptx")
        print("slides: 18")
    except PermissionError:
        print("NOTE: the presentation is open in PowerPoint; close it and rerun.")


if __name__ == "__main__":
    main()
