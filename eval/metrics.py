"""Scoring for the evaluation harness.

Pure functions only (no models, no data), so they can be tested on their own
and reused from a notebook. Each question is scored on four things:

- Retrieval: did the passages given to the LLM, and the "Sources" list, come
  from the articles labelled as relevant for the question? (needs labels)
- Refusal: did the model refuse when it should, and answer when it should?
- Citations: does every cited number point to a real passage, and does every
  sentence containing a figure carry a citation?
- Grounding: does every figure in the answer appear in the passages (or the
  question)? A cheap check for invented numbers.
"""
from __future__ import annotations

import re
from statistics import mean, median

CITATION_RE = re.compile(r"\[(\d+)\]")
# 1,234 / 1234 / 12.5 / $20,443 -- digits possibly grouped by commas, optional decimals
NUMBER_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")

MIN_CHECKED_NUMBER = 10      # numbers below this ("3 ships", "Q1") are too common to check meaningfully
MAX_ANSWER_WORDS = 150       # the limit the prompt asks for


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def strip_citations(text: str) -> str:
    return CITATION_RE.sub(" ", text)


def normalise_number(int_part: str, decimals: str | None) -> str:
    value = int_part.replace(",", "")
    if decimals and decimals.strip("0"):
        value += "." + decimals.rstrip("0")
    return value


def numbers_in(text: str) -> set[str]:
    """All numbers in a text, normalised (commas removed, trailing zeros dropped), citations ignored."""
    return {normalise_number(m.group(1), m.group(2)) for m in NUMBER_RE.finditer(strip_citations(text))}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]


def is_refusal(answer: str, refusal_phrase: str) -> bool:
    """True if the answer is (essentially only) the fixed refusal sentence."""
    phrase = refusal_phrase.lower().strip(' ."')
    text = answer.lower().strip()
    return phrase in text and len(text) <= len(phrase) + 40


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------
def retrieval_scores(ranked_links: list[str], relevant: set[str]) -> dict:
    """Hit, reciprocal rank and recall of a ranked list of article links against the relevant set.
    The list may repeat a link (two chunks of the same article); only its first position counts."""
    seen: list[str] = []
    for link in ranked_links:
        if link not in seen:
            seen.append(link)
    first_rank = next((i for i, link in enumerate(seen, start=1) if link in relevant), None)
    found = relevant.intersection(seen)
    return {
        "hit": first_rank is not None,
        "rr": 1.0 / first_rank if first_rank else 0.0,
        "recall": len(found) / len(relevant),
    }


# ---------------------------------------------------------------------------
# Per-question score
# ---------------------------------------------------------------------------
def score_question(question: dict, result: dict, refusal_phrase: str) -> dict:
    """Score one engine.answer() result against one entry of questions.jsonl.

    `result` needs: answer, context_chunks (list of dicts with link, chunk_text),
    sources (list of dicts with link), retrieval_ms, generation_ms.
    """
    answer = result.get("answer") or ""
    chunks = result.get("context_chunks") or []
    sources = result.get("sources") or []
    generated = result.get("generated", True)
    row: dict = {
        "id": question["id"],
        "category": question.get("category", ""),
        "question": question["question"],
        "expect": question.get("expect", "answer"),
        "time_sensitive": bool(question.get("time_sensitive")),
        "answer": answer,
        "retrieval_ms": result.get("retrieval_ms"),
        "generation_ms": result.get("generation_ms") if generated else None,
        "context_titles": [c.get("title", "") for c in chunks],
        "context_links": [c.get("link", "") for c in chunks],
    }

    # Retrieval (only when the question has been labelled)
    relevant = set(question.get("relevant_links") or [])
    row["labelled"] = bool(relevant)
    if relevant:
        ctx = retrieval_scores([c.get("link", "") for c in chunks], relevant)
        src = retrieval_scores([s.get("link", "") for s in sources], relevant)
        row.update({"context_hit": ctx["hit"], "context_rr": ctx["rr"], "context_recall": ctx["recall"],
                    "sources_hit": src["hit"], "sources_recall": src["recall"]})

    if not generated:            # retrieval-only run: nothing more to score
        return row

    # Refusal behaviour
    refused = is_refusal(answer, refusal_phrase)
    row["refused"] = refused
    row["refusal_correct"] = refused == (row["expect"] == "refuse")

    # Citations
    cited = sorted({int(n) for n in CITATION_RE.findall(answer)})
    row["cited"] = cited
    row["invalid_citations"] = [n for n in cited if not 1 <= n <= len(chunks)]
    sentences = split_sentences(answer)
    numeric_sentences = [s for s in sentences if any(float(n) >= MIN_CHECKED_NUMBER for n in numbers_in(s))]
    row["uncited_numeric_sentences"] = [s for s in numeric_sentences if not CITATION_RE.search(s)]
    row["has_citation"] = bool(cited)

    # Grounding of figures: every number >= 10 in the answer must appear in a passage or the question
    # The LLM also sees each passage's publication date and, for "recent" questions, the window label.
    seen_by_llm = [c.get("chunk_text", "") for c in chunks] + [str(c.get("date", "")) for c in chunks]
    seen_by_llm.append(str((result.get("recent") or {}).get("label", "")))
    source_numbers = numbers_in(" ".join(seen_by_llm)) | numbers_in(question["question"])
    answer_numbers = {n for n in numbers_in(answer) if float(n) >= MIN_CHECKED_NUMBER}
    row["answer_numbers"] = sorted(answer_numbers, key=float)
    row["ungrounded_numbers"] = sorted(answer_numbers - source_numbers, key=float)

    words = len(strip_citations(answer).split())
    row["words"] = words
    row["within_length"] = words <= MAX_ANSWER_WORDS

    # Optional: expected terms (case-insensitive) the answer should mention
    terms = question.get("expect_terms") or []
    if terms and not refused:
        low = answer.lower()
        row["terms_found"] = sum(t.lower() in low for t in terms) / len(terms)

    # One overall pass/fail per question, for the failure list in the report
    problems = []
    if not answer.strip():
        problems.append("empty answer")
    elif not row["refusal_correct"]:
        problems.append("refused when it should answer" if refused else "answered when it should refuse")
    if row["invalid_citations"]:
        problems.append(f"cites missing passage(s) {row['invalid_citations']}")
    if not refused and row["expect"] == "answer" and not cited:
        problems.append("no citations")
    if row["uncited_numeric_sentences"]:
        problems.append(f"{len(row['uncited_numeric_sentences'])} figure sentence(s) without citation")
    if row["ungrounded_numbers"]:
        problems.append(f"figures not in passages: {', '.join(row['ungrounded_numbers'])}")
    if not row["within_length"]:
        problems.append(f"{words} words (limit {MAX_ANSWER_WORDS})")
    if relevant and not row["context_hit"]:
        problems.append("no relevant article in the passages")
    row["problems"] = problems
    row["passed"] = not problems
    return row


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _rate(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r.get(key) is not None]
    return mean(float(v) for v in values) if values else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def summarise(rows: list[dict]) -> dict:
    """Headline numbers for a set of scored questions (all, or one category)."""
    ok = [r for r in rows if not r.get("error")]
    labelled = [r for r in ok if r.get("labelled")]
    generated = [r for r in ok if "refused" in r]
    should_answer = [r for r in generated if r["expect"] == "answer"]
    should_refuse = [r for r in generated if r["expect"] == "refuse"]
    gen_ms = [r["generation_ms"] for r in generated if r.get("generation_ms") is not None]
    ret_ms = [r["retrieval_ms"] for r in ok if r.get("retrieval_ms") is not None]
    return {
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "labelled": len(labelled),
        "context_hit@5": _rate(labelled, "context_hit"),
        "context_mrr": _rate(labelled, "context_rr"),
        "context_recall": _rate(labelled, "context_recall"),
        "sources_hit": _rate(labelled, "sources_hit"),
        "sources_recall": _rate(labelled, "sources_recall"),
        "pass_rate": _rate(generated, "passed"),
        "false_refusal_rate": _rate(should_answer, "refused"),
        "correct_refusal_rate": _rate(should_refuse, "refused"),
        "answers_with_citations": _rate([r for r in should_answer if not r["refused"]], "has_citation"),
        "answers_with_ungrounded_figures":
            mean(bool(r["ungrounded_numbers"]) for r in generated) if generated else None,
        "answers_with_uncited_figures":
            mean(bool(r["uncited_numeric_sentences"]) for r in generated) if generated else None,
        "within_length": _rate(generated, "within_length"),
        "citation_support": _rate([r for r in generated if r.get("citation_support") is not None],
                                  "citation_support"),
        "retrieval_ms_p50": median(ret_ms) if ret_ms else None,
        "generation_ms_p50": median(gen_ms) if gen_ms else None,
        "generation_ms_p90": _percentile(gen_ms, 90),
    }
