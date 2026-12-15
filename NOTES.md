# Learning notes: LLM Evaluation System

## The big idea
A RAG app can fail in two places:
1. **Retrieval:** it fetched the wrong chunks.
2. **Generation:** it had the right chunks but wrote a wrong, made-up or off-topic answer.

Evaluation means measuring both, automatically, every time something changes
(the prompt, the model, k, the chunking). Then you can say with numbers
"this change made it better / worse" instead of "it looks fine to me".

## The pipeline
```
PDF -> file_reader -> chunks -> indexing (embeddings + vector store)
                                       |
question -> agent -> search_pdf tool -> top-k chunks -> gpt-4o -> answer
                                       |
run_rag.py      saves question, expected answer, actual answer, retrieved chunks
evaluate_run.py DeepEval scores each row with 4 metrics (LLM-as-a-judge)
compare_runs.py baseline vs experiment (a regression check)
dashboard.py    all runs side by side + which questions failed
```

## Files, one line each
| File | What it does |
|---|---|
| `rag/file_reader.py` | PDF -> list of paragraphs (PyMuPDF "blocks", sorted in reading order) |
| `rag/indexing.py` | Embeds chunks with `text-embedding-3-large`, stores them in an in-memory vector store (built once, cached) |
| `rag/prompts.py` | System prompt: always search first, answer only from retrieved text, say "not enough information" otherwise |
| `rag/schemas.py` | Pydantic `Answer` model: structured output makes answers easy to test |
| `rag/agent.py` | LangChain agent with one tool (`search_pdf`). `ask(question, k)` returns the answer and the exact chunks retrieved |
| `data/eval_dataset.jsonl` | 20 golden question / expected-answer pairs, including 1 the PDF cannot answer |
| `run_rag.py` | Runs all 20 questions, saves `runs/<name>/results.jsonl` |
| `evaluate_run.py` | Scores the run with DeepEval, saves per-question scores and a summary |
| `compare_runs.py` | Prints the metric change between two runs and flags drops |
| `dashboard.py` | Streamlit UI: averages per run, chart, failing questions |
| `single_tests/` | One metric, one hand-written case: the fastest way to understand a metric |

## The 4 metrics
| Metric | Question it answers | Judges using | Catches |
|---|---|---|---|
| **Answer relevancy** | Does the answer address the question? | question + answer | rambling, off-topic answers |
| **Faithfulness** | Is every claim in the answer supported by the retrieved chunks? | answer + retrieved chunks | **hallucination** |
| **Contextual relevancy** | Were the retrieved chunks about the question? | question + retrieved chunks | **bad retrieval** |
| **Correctness (GEval)** | Does the answer match the expected answer? | answer + expected answer | wrong facts |

- Each metric gives a score from 0 to 1. A row **passes** if score >= 0.7 (the threshold).
- How faithfulness works inside: the judge LLM pulls out each claim in the answer, checks each claim against the context, and the score = supported claims / total claims.
- **GEval** = you write the criteria in plain English; the judge turns them into steps and scores. This is "LLM-as-a-judge" with a custom rubric.

## LLM-as-a-judge: what to know (interview gold)
- The judge is itself an LLM, so **scores can change between runs**. Treat small differences (±0.02) as noise.
- Known biases: prefers longer answers, prefers its own model family's style, can be inconsistent.
- Make it more reliable: clear criteria, temperature 0, ask for a reason (DeepEval does), and **check the judge against human labels** on a sample.
- Cost: every metric is several LLM calls per question. 20 questions x 4 metrics is about 100+ calls.

## Experiments: what "k" is
`k` = how many chunks the retriever returns per search.
- Small k (1): focused context, but may miss the answer -> correctness drops.
- Large k (5): more likely to include the answer, but more noise -> contextual relevancy drops.
Running k=1, 2, 3 and comparing is a small **regression benchmark**: same test set, one change, compare numbers.

## What I changed from the tutorial (and why)
1. **Faithfulness is judged against the real retrieved chunks.** In the tutorial the agent writes its own `context` field, so the judge compares the answer to the model's own summary. That makes faithfulness close to 1.0 even if retrieval was bad. Now `ask()` records the exact chunks the tool returned.
2. **One script set, configurable k** (`--k`), instead of copying v1/v2/v3 files. Each run gets its own folder in `runs/` with a config, results, scores and summary.
3. **Scores are matched back by question**, not by position, so a reordered result list can't mix rows.
4. **Line breaks inside a paragraph are actually joined** (`\s*\n\s*`); the original regex only matched `\r`.
5. **Prompt and tool names match** (the original prompt referred to a tool name that did not exist).
6. **Added an unanswerable question** to test that the app says "not enough information" instead of making something up.
7. Dashboard shows **which questions failed**, not only averages.

## Commands
```bash
uv run python single_tests/test_faithfulness.py   # try one metric
uv run python run_rag.py --k 3                     # answer all 20 questions
uv run python evaluate_run.py --name k3            # score them
uv run python run_rag.py --k 1 && uv run python evaluate_run.py --name k1
uv run python compare_runs.py k3 k1                # what changed?
uv run streamlit run dashboard.py                  # see everything
```

## Next ("improvise") ideas
- Point the same harness at my production RAG on AWS Bedrock.
- Add a hallucination test set: questions about things not in the PDF.
- Consistency check: ask each question 3 times / reworded, compare answers.
- Run a small smoke set in GitHub Actions on every push; fail if scores drop.
- Check the judge: hand-label 20 answers, measure agreement with GEval.
