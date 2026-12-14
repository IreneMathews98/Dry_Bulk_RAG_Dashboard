"""Tests for the evaluation harness. They need no data, models or Ollama.

    python eval/test_eval.py          # or: python -m pytest eval/
"""
import json
import sys
import tempfile
import types
from pathlib import Path

import pandas as pd

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from metrics import is_refusal, numbers_in, retrieval_scores, score_question, summarise  # noqa: E402

REFUSAL = "The articles don't contain enough information to answer this question."


def chunk(link, text, title="t"):
    return {"link": link, "chunk_text": text, "title": title}


# --- metrics ---------------------------------------------------------------
def test_numbers_are_normalised_and_citations_ignored():
    # the 5 in "C5TC" and the 182 in "C8_182" are part of codes, not figures
    assert numbers_in("C5TC and C8_182 rose to $20,443/day [2] and 12.50% [10]") == {"20443", "12.5"}


def test_passage_dates_count_as_grounded():
    q = {"id": "q", "question": "Latest BDI?"}
    res = {"answer": "As of 5 December 2025 the BDI was 1,500 points [1].",
           "context_chunks": [{"link": "L1", "chunk_text": "The BDI was 1,500 points.",
                               "date": pd.Timestamp("2025-12-05")}], "sources": []}
    assert score_question(q, res, REFUSAL)["ungrounded_numbers"] == []


def test_refusal_detection():
    assert is_refusal(REFUSAL, REFUSAL)
    assert is_refusal('"' + REFUSAL + '"', REFUSAL)
    long_partial = "Capesize rates rose [1]. " + REFUSAL + " The passages do not cover Panamax at all, sadly."
    assert not is_refusal(long_partial, REFUSAL)


def test_retrieval_scores_dedupe_and_rank():
    s = retrieval_scores(["a", "a", "b", "c"], {"b", "z"})
    assert s == {"hit": True, "rr": 0.5, "recall": 0.5}
    assert retrieval_scores(["a"], {"z"}) == {"hit": False, "rr": 0.0, "recall": 0.0}


def test_good_answer_passes():
    q = {"id": "q", "question": "How did Capesize do?", "relevant_links": ["L1"]}
    res = {"answer": "The C5TC rose to $20,443/day on 5 March 2025 [1].",
           "context_chunks": [chunk("L1", "C5TC closed at $20,443 per day on 5 March 2025.")],
           "sources": [{"link": "L1"}], "retrieval_ms": 900, "generation_ms": 15000}
    row = score_question(q, res, REFUSAL)
    assert row["passed"], row["problems"]
    assert row["context_hit"] and row["context_rr"] == 1.0


def test_invented_and_uncited_figures_are_flagged():
    q = {"id": "q", "question": "How did Capesize do?"}
    res = {"answer": "Rates hit $31,000/day. The BDI was 1,500 points [3].",
           "context_chunks": [chunk("L1", "The BDI was 1,500 points.")], "sources": []}
    row = score_question(q, res, REFUSAL)
    assert row["ungrounded_numbers"] == ["31000"]
    assert len(row["uncited_numeric_sentences"]) == 1
    assert row["invalid_citations"] == [3]
    assert not row["passed"]


def test_refusal_expectations():
    q_refuse = {"id": "x", "question": "Bitcoin price?", "expect": "refuse"}
    q_answer = {"id": "a", "question": "Capesize?", "expect": "answer"}
    res = {"answer": REFUSAL, "context_chunks": [], "sources": []}
    assert score_question(q_refuse, res, REFUSAL)["passed"]
    row = score_question(q_answer, res, REFUSAL)
    assert row["refused"] and not row["refusal_correct"]


def test_retrieval_only_rows_have_no_answer_scores():
    q = {"id": "q", "question": "x", "relevant_links": ["L1"]}
    res = {"answer": "", "generated": False, "context_chunks": [chunk("L2", "")], "sources": [{"link": "L1"}]}
    row = score_question(q, res, REFUSAL)
    assert "refused" not in row and row["sources_hit"] and not row["context_hit"]
    s = summarise([row])
    assert s["context_hit@5"] == 0.0 and s["pass_rate"] is None


# --- end to end with a stand-in engine ---------------------------------------
def fake_modules():
    """Stand-ins for rag_engine and rag_system_prompt, so run_eval can run without data or models."""
    articles = pd.DataFrame({"date_parsed": pd.to_datetime(["2026-11-30", "2026-12-01"])})
    chunks_df = pd.DataFrame({"chunk_id": [0, 1]})

    def generate_answer(question, context_block, **kw):
        return "The BDI rose to 1,500 points [1].", 1234.0

    class Engine:
        def __init__(self):
            self.articles, self.chunks = articles, chunks_df

        def build(self):
            pass

        def answer(self, question, n_sources=8, cancel=None):
            ctx = [chunk("L1", "The BDI rose to 1,500 points on Friday.", "BDI up")]
            if "Bitcoin" in question:
                text, ms = REFUSAL, 500.0
            else:
                # look the function up on the module, as the real engine does, so the
                # retrieval-only patch takes effect
                text, ms = fake.generate_answer(question, "")
            return {"answer": text, "context_chunks": ctx, "sources": [{"link": "L1"}],
                    "retrieval_ms": 800.0, "generation_ms": ms, "recent": None}

    fake = types.ModuleType("rag_engine")
    fake.generate_answer = generate_answer
    fake.engine = Engine()
    fake.OLLAMA_MODEL = "fake-llm"
    fake.EMBED_MODEL_NAME = "fake-embed"
    fake.RERANK_MODEL_NAME = "fake-rerank"
    fake.ensure_ollama_model = lambda name: None
    prompt = types.ModuleType("rag_system_prompt")
    prompt.RAG_REFUSAL_PHRASE = REFUSAL
    prompt.RAG_SYSTEM_PROMPT = "system prompt"
    return fake, prompt


def run_with_fakes(extra_args):
    import run_eval
    fake, prompt = fake_modules()
    sys.modules["rag_engine"], sys.modules["rag_system_prompt"] = fake, prompt
    report_copy = EVAL_DIR / "report.md"
    kept = report_copy.read_text(encoding="utf-8") if report_copy.exists() else None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            qfile = Path(tmp) / "q.jsonl"
            qfile.write_text("\n".join(json.dumps(q) for q in [
                {"id": "a", "category": "market", "question": "How is the BDI?", "relevant_links": ["L1"]},
                {"id": "x", "category": "should_refuse", "question": "Bitcoin price?", "expect": "refuse"},
            ]), encoding="utf-8")
            out = Path(tmp) / "results"
            assert run_eval.main(["--questions", str(qfile), "--out", str(out)] + extra_args) == 0
            run_dir = next(out.iterdir())
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            report = (run_dir / "report.md").read_text(encoding="utf-8")
            assert len((run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()) == 2
            return summary, report
    finally:
        sys.modules.pop("rag_engine", None)
        sys.modules.pop("rag_system_prompt", None)
        if kept is None:
            report_copy.unlink(missing_ok=True)
        else:
            report_copy.write_text(kept, encoding="utf-8")


def test_full_run_end_to_end():
    summary, report = run_with_fakes([])
    o = summary["overall"]
    assert o["questions"] == 2 and o["labelled"] == 1
    assert o["context_hit@5"] == 1.0 and o["pass_rate"] == 1.0 and o["correct_refusal_rate"] == 1.0
    assert "# Evaluation report" in report and "| should_refuse |" in report


def test_retrieval_only_end_to_end():
    summary, report = run_with_fakes(["--retrieval-only"])
    o = summary["overall"]
    assert summary["run"]["mode"] == "retrieval only"
    assert o["context_hit@5"] == 1.0 and o["pass_rate"] is None


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
