"""Write the Markdown report for one evaluation run."""
from __future__ import annotations

from pathlib import Path

# (key in summary, label, kind) -- kind decides formatting and which direction is better
METRICS = [
    ("context_hit@5", "Relevant article among the 5 passages", "rate_up"),
    ("context_mrr", "MRR of the first relevant passage", "score_up"),
    ("context_recall", "Share of relevant articles in the passages", "rate_up"),
    ("sources_hit", "Relevant article in the Sources list", "rate_up"),
    ("sources_recall", "Share of relevant articles in the Sources list", "rate_up"),
    ("pass_rate", "Answers with no problems found", "rate_up"),
    ("false_refusal_rate", "Refused although it should answer", "rate_down"),
    ("correct_refusal_rate", "Refused when it should refuse", "rate_up"),
    ("answers_with_citations", "Answers that cite passages", "rate_up"),
    ("answers_with_uncited_figures", "Answers with a figure but no citation", "rate_down"),
    ("answers_with_ungrounded_figures", "Answers with a figure not found in the passages", "rate_down"),
    ("citation_support", "Cited sentences the judge model found supported", "rate_up"),
    ("within_length", "Answers within 150 words", "rate_up"),
    ("retrieval_ms_p50", "Retrieval time, median", "ms_down"),
    ("generation_ms_p50", "Generation time, median", "ms_down"),
    ("generation_ms_p90", "Generation time, 90th percentile", "ms_down"),
]


def fmt(value, kind: str) -> str:
    if value is None:
        return "–"
    if kind.startswith("rate"):
        return f"{value:.0%}"
    if kind.startswith("ms"):
        return f"{value / 1000:.1f} s"
    return f"{value:.2f}"


def fmt_delta(new, old, kind: str) -> str:
    if new is None or old is None:
        return ""
    diff = new - old
    if abs(diff) < 1e-9:
        return "="
    better = diff > 0 if kind.endswith("up") else diff < 0
    mark = "better" if better else "worse"
    if kind.startswith("rate"):
        return f"{diff * 100:+.0f} pts ({mark})"
    if kind.startswith("ms"):
        return f"{diff / 1000:+.1f} s ({mark})"
    return f"{diff:+.2f} ({mark})"


def md_escape(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def write_report(path: Path, summary: dict, rows: list[dict], previous: dict | None = None) -> None:
    run, overall = summary["run"], summary["overall"]
    prev = previous["overall"] if previous else None
    lines = [
        "# Evaluation report",
        "",
        f"- **Run:** {run['timestamp']} ({run['mode']}), commit `{run['git_commit']}`",
        f"- **Models:** LLM `{run['llm'] or '–'}`, embeddings `{run['embed_model']}`, "
        f"reranker `{run['rerank_model']}`" + (f", judge `{run['judge']}`" if run.get("judge") else ""),
        f"- **System prompt:** sha `{run['system_prompt_sha']}`",
        f"- **Data:** {run['articles']:,} articles, {run['chunks']:,} chunks, newest article {run['newest_article']}",
        f"- **Questions:** {overall['questions']} ({overall['labelled']} with labelled relevant articles"
        + (f", {overall['errors']} errors" if overall["errors"] else "") + ")",
    ]
    if previous:
        p = previous["run"]
        lines.append(f"- **Compared with:** {p['timestamp']} ({p['mode']}), commit `{p['git_commit']}`, "
                     f"prompt sha `{p['system_prompt_sha']}`")
    lines += ["", "## Overall", ""]

    header = "| Metric | Value |" + (" Previous | Change |" if prev else "")
    lines += [header, "|---|---|" + ("---|---|" if prev else "")]
    for key, label, kind in METRICS:
        if overall.get(key) is None and not (prev and prev.get(key) is not None):
            continue
        line = f"| {label} | {fmt(overall.get(key), kind)} |"
        if prev:
            line += f" {fmt(prev.get(key), kind)} | {fmt_delta(overall.get(key), prev.get(key), kind)} |"
        lines.append(line)
    if overall["labelled"] == 0:
        lines += ["", "_Retrieval scores need labelled questions: run `python eval/label.py` once._"]

    # Per category
    lines += ["", "## By category", "",
              "| Category | Questions | Hit@5 | MRR | Pass | False refusals | Ungrounded figures |",
              "|---|---|---|---|---|---|---|"]
    for cat, s in summary["by_category"].items():
        lines.append(f"| {cat} | {s['questions']} | {fmt(s['context_hit@5'], 'rate')} | "
                     f"{fmt(s['context_mrr'], 'score')} | {fmt(s['pass_rate'], 'rate')} | "
                     f"{fmt(s['false_refusal_rate'], 'rate')} | {fmt(s['answers_with_ungrounded_figures'], 'rate')} |")

    # Problems, question by question
    failed = [r for r in rows if r.get("error") or r.get("problems")]
    lines += ["", f"## Questions with problems ({len(failed)})", ""]
    if not failed:
        lines.append("None.")
    for r in failed:
        lines.append(f"### {r['id']} · {r.get('category', '')}")
        lines.append("")
        lines.append(f"**Q:** {r['question']}")
        lines.append("")
        if r.get("error"):
            lines.append(f"**Error:** `{r['error']}`")
        else:
            lines.append("**Problems:** " + "; ".join(r["problems"]))
            if r.get("answer"):
                lines += ["", "> " + r["answer"].strip().replace("\n", "\n> ")]
            if r.get("uncited_numeric_sentences"):
                lines.append("")
            for s in r.get("uncited_numeric_sentences", []):
                lines.append(f"- uncited: _{md_escape(s)}_")
            if r.get("context_titles"):
                lines += ["", "<details><summary>Passages used</summary>", ""]
                lines += [f"{i}. {md_escape(t)}" for i, t in enumerate(r["context_titles"], start=1)]
                lines += ["", "</details>"]
        lines.append("")

    # Compact table of every question
    lines += ["## All questions", "",
              "| Id | Category | Hit@5 | Refused | Cited | Ungrounded figures | Words | Gen. time | Result |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("error"):
            lines.append(f"| {r['id']} | {r.get('category', '')} | | | | | | | error |")
            continue
        hit = "–" if "context_hit" not in r else ("yes" if r["context_hit"] else "no")
        if "refused" not in r:   # retrieval-only run
            lines.append(f"| {r['id']} | {r['category']} | {hit} | | | | | | |")
            continue
        gen = fmt(r.get("generation_ms"), "ms")
        lines.append(
            f"| {r['id']} | {r['category']} | {hit} | {'yes' if r['refused'] else 'no'} | "
            f"{','.join(map(str, r['cited'])) or '–'} | {', '.join(r['ungrounded_numbers']) or '–'} | "
            f"{r['words']} | {gen} | {'pass' if r['passed'] else 'problems'} |")

    lines += ["", "---", "",
              "_How to read this:_ **Hit@5 / MRR** need labelled questions and measure the search. "
              "**Ungrounded figures** are numbers in the answer that don't appear in any passage or in the "
              "question; most are invented or mis-copied figures, but a reformatted number (\"20k\" for "
              "\"20,000\") is also flagged, so check them by hand. Time-sensitive questions (\"current\", "
              "\"recent\") depend on the newest data, so compare them only between runs on the same data."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
