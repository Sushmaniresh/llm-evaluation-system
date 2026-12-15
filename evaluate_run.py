"""Score a saved run with DeepEval (LLM-as-a-judge) and write a summary.

Usage:  uv run python evaluate_run.py --name k3
Reads:  runs/k3/results.jsonl
Writes: runs/k3/evaluated.jsonl (per-question scores) and runs/k3/summary.json (averages)
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from deepeval import evaluate
from deepeval.evaluate import CacheConfig
from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from dotenv import load_dotenv

load_dotenv()

THRESHOLD = 0.7
# DeepEval metric name -> our column name
METRIC_KEYS = {
    "Answer Relevancy": "answer_relevancy",
    "Faithfulness": "faithfulness",
    "Contextual Relevancy": "context_relevancy",
    "Correctness [GEval]": "correctness",
}

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True, help="run folder under runs/")
args = parser.parse_args()
run_dir = Path("runs") / args.name

with open(run_dir / "results.jsonl", encoding="utf-8") as f:
    results = [json.loads(line) for line in f]

test_cases = [
    LLMTestCase(
        input=r["question"],
        actual_output=r["actual_answer"],
        expected_output=r["expected_answer"],
        retrieval_context=r["retrieval_context"] or ["(nothing retrieved)"],
    )
    for r in results
]

metrics = [
    AnswerRelevancyMetric(threshold=THRESHOLD),      # does the answer address the question?
    FaithfulnessMetric(threshold=THRESHOLD),         # is every claim supported by the retrieved chunks?
    ContextualRelevancyMetric(threshold=THRESHOLD),  # were the retrieved chunks relevant to the question?
    GEval(                                           # does the answer match the expected answer?
        name="Correctness",
        criteria="Determine whether the actual output is factually correct compared to the expected output.",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        threshold=THRESHOLD,
    ),
]

evaluation = evaluate(
    test_cases=test_cases,
    metrics=metrics,
    cache_config=CacheConfig(use_cache=False, write_cache=False),
)

# evaluate() can return results in a different order, so match them back by question.
scores_by_question = {}
for tr in evaluation.test_results:
    scores = {}
    for m in tr.metrics_data or []:
        key = METRIC_KEYS.get(m.name) or ("correctness" if m.name.lower().startswith("correctness") else None)
        if key:
            scores[key] = m.score
    scores_by_question[tr.input] = scores

evaluated = [{**r, **scores_by_question.get(r["question"], {})} for r in results]
with open(run_dir / "evaluated.jsonl", "w", encoding="utf-8") as f:
    for r in evaluated:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

config = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
summary = {"run": args.name, "retriever_k": config.get("k"), "test_cases": len(evaluated), "threshold": THRESHOLD, "metrics": {}}

print(f"\n========== Summary: {args.name} ==========")
for key in METRIC_KEYS.values():
    vals = [r[key] for r in evaluated if r.get(key) is not None]
    passed = sum(v >= THRESHOLD for v in vals)
    summary["metrics"][key] = {"mean": mean(vals) if vals else None, "pass_rate": passed / len(vals) if vals else None}
    print(f"{key:<18} mean {mean(vals):.3f}   passed {passed}/{len(vals)}")

(run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"\nSaved {run_dir / 'evaluated.jsonl'} and {run_dir / 'summary.json'}")
