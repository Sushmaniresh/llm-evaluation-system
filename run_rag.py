"""Run every question in the dataset through the RAG pipeline and save the answers.

Usage:  uv run python run_rag.py --k 3
Output: runs/k3/results.jsonl
"""
import argparse
import json
from pathlib import Path

from rag.agent import ask

parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=3, help="chunks to retrieve per search")
parser.add_argument("--name", help="run name (default: k<k>)")
parser.add_argument("--dataset", default="data/eval_dataset.jsonl")
args = parser.parse_args()

run_dir = Path("runs") / (args.name or f"k{args.k}")
run_dir.mkdir(parents=True, exist_ok=True)

with open(args.dataset, encoding="utf-8") as f:
    cases = [json.loads(line) for line in f]

results = []
for i, case in enumerate(cases, 1):
    print(f"[{i}/{len(cases)}] {case['question']}")
    rag = ask(case["question"], k=args.k)
    results.append({**case, "actual_answer": rag["answer"], "retrieval_context": rag["retrieval_context"]})
    print(f"   -> {rag['answer']}")

out = run_dir / "results.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

(run_dir / "config.json").write_text(json.dumps({"k": args.k, "dataset": args.dataset}, indent=2))
print(f"\nSaved {len(results)} answers to {out}")
