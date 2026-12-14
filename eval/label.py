"""Label which articles correctly answer each evaluation question.

Retrieval can only be scored once each question lists the articles that answer it.
Those can only be picked by looking at your data, so this script shows the search
results for each unlabelled question and you type the numbers of the relevant ones.
Labels are saved by article link (stable across index rebuilds) into questions.jsonl
after every question, so you can stop at any time and continue later.

    python eval/label.py                 # all unlabelled questions
    python eval/label.py --ids m1,h1     # (re)label chosen questions
    python eval/label.py --relabel       # go through every question again

Tip: label generously. An article counts as relevant if a good answer could be
written from it, not only if it is the single best one. Questions that should be
refused are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from datetime import date
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(ROOT))

from run_eval import DEFAULT_QUESTIONS, load_questions  # noqa: E402


def save_questions(path: Path, questions: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    tmp.replace(path)


def candidates(engine, question: str, k: int) -> tuple[list[dict], dict | None]:
    """Articles behind the 5 passages first (what the LLM sees), then the rest of the Sources list."""
    result = engine.answer(question, n_sources=k)
    seen, out = set(), []
    for c in result["context_chunks"]:
        if c["link"] not in seen:
            seen.add(c["link"])
            out.append({**c, "in_context": True})
    for s in result["sources"]:
        if s["link"] not in seen:
            seen.add(s["link"])
            out.append({**s, "in_context": False})
    return out, result.get("recent")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--ids", help="comma-separated question ids")
    parser.add_argument("--relabel", action="store_true", help="also show questions that already have labels")
    parser.add_argument("-k", type=int, default=15, help="number of search results to show")
    args = parser.parse_args(argv)

    questions = load_questions(args.questions)
    wanted = {i.strip() for i in args.ids.split(",")} if args.ids else None
    todo = [q for q in questions
            if q.get("expect", "answer") == "answer"
            and (wanted is None or q["id"] in wanted)
            and (args.relabel or wanted or not q.get("relevant_links"))]
    if not todo:
        print("Nothing to label.")
        return 0

    import rag_engine
    rag_engine.generate_answer = lambda *a, **k: ("", 0.0)   # search only, no LLM needed
    engine = rag_engine.engine
    print("Building the engine...")
    engine.build()

    for n, q in enumerate(todo, start=1):
        found, recent = candidates(engine, q["question"], args.k)
        print("\n" + "=" * 100)
        print(f"[{n}/{len(todo)}] {q['id']} ({q.get('category', '')}): {q['question']}")
        if recent:
            print(f"    searched only: {recent.get('label')}")
        if q.get("notes"):
            print(f"    note: {q['notes']}")
        current = set(q.get("relevant_links") or [])
        for i, c in enumerate(found, start=1):
            date_str = c["date"].strftime("%Y-%m-%d") if c.get("date") is not None and c["date"] == c["date"] else "????"
            mark = "*" if c["link"] in current else " "
            where = "passage" if c["in_context"] else "source "
            print(f"{mark}{i:3d}. [{where}] {date_str}  {c['source'][:10]:10s}  {c['title']}")
            if c.get("chunk_text"):
                print(textwrap.indent(textwrap.shorten(c["chunk_text"], 220), " " * 22))
        print("\nRelevant numbers (e.g. 1 3 4), Enter = keep current, n = none relevant, s = skip, q = quit")
        reply = input("> ").strip().lower()
        if reply == "q":
            break
        if reply in ("", "s"):
            continue
        if reply == "n":
            q["relevant_links"] = []
            q["no_relevant_found"] = True
        else:
            try:
                picks = [found[int(x) - 1]["link"] for x in reply.replace(",", " ").split()]
            except (ValueError, IndexError):
                print("Not understood; question skipped.")
                continue
            q["relevant_links"] = picks
            q.pop("no_relevant_found", None)
        q["labelled_on"] = date.today().isoformat()
        save_questions(args.questions, questions)
        print(f"Saved {len(q['relevant_links'])} article(s).")

    labelled = sum(bool(q.get("relevant_links")) for q in questions)
    print(f"\n{labelled} of {len(questions)} questions have labels.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
