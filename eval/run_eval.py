"""Run the evaluation set through the RAG engine and write a report.

From the repository root (with Ollama running and data/ in place):

    python eval/run_eval.py                      # full run: retrieval + answers (~15 min for 40 questions)
    python eval/run_eval.py --retrieval-only     # no LLM: retrieval scores only, a few minutes
    python eval/run_eval.py --category ffa       # one category
    python eval/run_eval.py --ids m1,h1,x2       # chosen questions
    python eval/run_eval.py --judge qwen3:4b-instruct   # also ask an LLM whether each cited sentence is supported
    python eval/run_eval.py --compare eval/results/<earlier run>/summary.json

Each run writes eval/results/<timestamp>/ (raw answers, scores, summary.json, report.md;
not tracked by git) and copies the report to eval/report.md.

Don't run it while the app is running: both load the same models and compete for Ollama.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(ROOT))

from metrics import score_question, split_sentences, summarise, CITATION_RE  # noqa: E402
from report import write_report  # noqa: E402

DEFAULT_QUESTIONS = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select(questions: list[dict], ids: str | None, category: str | None, limit: int | None) -> list[dict]:
    if ids:
        wanted = {i.strip() for i in ids.split(",")}
        questions = [q for q in questions if q["id"] in wanted]
    if category:
        questions = [q for q in questions if q.get("category") == category]
    return questions[:limit] if limit else questions


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ("+uncommitted changes" if dirty else "")
    except Exception:
        return "unknown"


def judge_support(rag_engine, model: str, sentence: str, passages: list[str]) -> bool | None:
    """Ask an LLM whether the cited passages support one sentence of the answer. None if it can't tell."""
    prompt = (
        "Passages:\n" + "\n\n".join(passages) +
        f"\n\nClaim: {CITATION_RE.sub('', sentence).strip()}\n\n"
        "Is every fact and figure in the claim stated in the passages? Answer with one word: YES or NO."
    )
    reply = rag_engine.ollama.chat(model=model, messages=[{"role": "user", "content": prompt}],
                                   options={"temperature": 0, "num_predict": 5, "num_ctx": 8192})
    text = reply["message"]["content"].strip().upper()
    if text.startswith("YES"):
        return True
    if text.startswith("NO"):
        return False
    return None


def citation_support(rag_engine, model: str, answer: str, chunks: list[dict]) -> float | None:
    """Share of cited sentences that the judge model says are supported by the passages they cite."""
    verdicts = []
    for sentence in split_sentences(answer):
        nums = [int(n) for n in CITATION_RE.findall(sentence)]
        passages = [chunks[n - 1]["chunk_text"] for n in nums if 1 <= n <= len(chunks)]
        if passages:
            verdict = judge_support(rag_engine, model, sentence, passages)
            if verdict is not None:
                verdicts.append(verdict)
    return sum(verdicts) / len(verdicts) if verdicts else None


def to_jsonable(obj):
    """Timestamps, numpy numbers etc. -> plain JSON values."""
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "isoformat"):
        try:
            return obj.isoformat()
        except ValueError:   # NaT
            return None
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--ids", help="comma-separated question ids")
    parser.add_argument("--category")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--n-sources", type=int, default=10, help="size of the Sources list (5-10 in the app)")
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM; score retrieval only")
    parser.add_argument("--judge", metavar="MODEL", help="Ollama model that checks each cited sentence")
    parser.add_argument("--compare", type=Path, help="summary.json of an earlier run, shown side by side")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    questions = select(load_questions(args.questions), args.ids, args.category, args.limit)
    if not questions:
        print("No questions selected.")
        return 1

    import rag_engine  # heavy import (faiss, sentence-transformers): only once we know there is work
    from rag_system_prompt import RAG_REFUSAL_PHRASE, RAG_SYSTEM_PROMPT

    if args.retrieval_only:
        # engine.answer() calls the module-level generate_answer; replacing it keeps every
        # other step (spelling, recency window, both retrieval passes) exactly as in the app.
        rag_engine.generate_answer = lambda *a, **k: ("", 0.0)
    else:
        rag_engine.ensure_ollama_model(rag_engine.OLLAMA_MODEL)

    engine = rag_engine.engine
    print("Building the engine (same start-up as the app)...")
    t0 = time.perf_counter()
    engine.build()
    print(f"Engine ready in {time.perf_counter() - t0:.0f}s: "
          f"{len(engine.articles):,} articles, {len(engine.chunks):,} chunks.")

    rows, raw = [], []
    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] {q['id']}: {q['question']}", flush=True)
        try:
            result = engine.answer(q["question"], n_sources=args.n_sources)
            result["generated"] = not args.retrieval_only
            row = score_question(q, result, RAG_REFUSAL_PHRASE)
            if args.judge and not args.retrieval_only and not row.get("refused"):
                row["citation_support"] = citation_support(rag_engine, args.judge, result["answer"],
                                                           result["context_chunks"])
            raw.append(to_jsonable(result))
        except Exception as exc:  # one broken question shouldn't lose the whole run
            row = {"id": q["id"], "category": q.get("category", ""), "question": q["question"],
                   "error": f"{type(exc).__name__}: {exc}"}
            raw.append({"question": q["question"], "error": row["error"]})
        status = "error" if row.get("error") else ("pass" if row.get("passed", True) else "; ".join(row["problems"]))
        print(f"    -> {status}")
        rows.append(row)

    latest = engine.articles["date_parsed"].max()
    run_info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": "retrieval only" if args.retrieval_only else "full",
        "git_commit": git_commit(),
        "llm": None if args.retrieval_only else rag_engine.OLLAMA_MODEL,
        "judge": args.judge,
        "embed_model": rag_engine.EMBED_MODEL_NAME,
        "rerank_model": rag_engine.RERANK_MODEL_NAME,
        "system_prompt_sha": hashlib.sha256(RAG_SYSTEM_PROMPT.encode()).hexdigest()[:10],
        "articles": len(engine.articles),
        "chunks": len(engine.chunks),
        "newest_article": latest.strftime("%Y-%m-%d") if latest == latest else None,
        "questions_file": str(args.questions.relative_to(ROOT) if args.questions.is_relative_to(ROOT) else args.questions),
    }
    summary = {"run": run_info, "overall": summarise(rows),
               "by_category": {c: summarise([r for r in rows if r.get("category") == c])
                               for c in dict.fromkeys(r.get("category", "") for r in rows)}}
    previous = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None

    run_dir = args.out / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "answers.jsonl").open("w", encoding="utf-8") as f:
        for item in raw:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (run_dir / "scores.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    report_path = run_dir / "report.md"
    write_report(report_path, summary, rows, previous)
    shutil.copyfile(report_path, EVAL_DIR / "report.md")

    print(f"\nReport: {report_path}  (copied to eval/report.md)")
    o = summary["overall"]
    for key in ("context_hit@5", "context_mrr", "pass_rate", "false_refusal_rate", "correct_refusal_rate",
                "answers_with_ungrounded_figures"):
        if o.get(key) is not None:
            print(f"  {key:32s} {o[key]:.2f}")
    if o["labelled"] == 0:
        print("  (no questions labelled yet: run eval/label.py to get retrieval scores)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
