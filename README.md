# LLM Evaluation System

An evaluation lab for a RAG (retrieval-augmented generation) app: answer questions about a PDF, score every answer with **DeepEval** (LLM-as-a-judge), and compare runs to catch regressions.

**Stack:** Python 3.12 · LangChain agents · OpenAI (`gpt-4o`, `text-embedding-3-large`) · DeepEval · Streamlit · uv

## What it measures
| Metric | Checks | Catches |
|---|---|---|
| Answer relevancy | Does the answer address the question? | Off-topic answers |
| Faithfulness | Is every claim supported by the retrieved chunks? | Hallucination |
| Contextual relevancy | Were the retrieved chunks relevant? | Bad retrieval |
| Correctness (GEval) | Does the answer match the expected answer? | Wrong facts |

## How it works
```
PDF -> chunks -> embeddings (in-memory vector store)
question -> LangChain agent -> search_pdf tool (top-k chunks) -> gpt-4o -> structured answer
results -> DeepEval (4 metrics, threshold 0.7) -> per-question scores + run summary -> compare / dashboard
```
Faithfulness and contextual relevancy are judged against the **exact chunks the retriever returned**, so retrieval problems show up in the scores.

## Run it
```bash
uv sync
cp .env.example .env            # add your OPENAI_API_KEY
uv run python run_rag.py --k 3          # answer the 20 golden questions
uv run python evaluate_run.py --name k3 # score them
uv run python run_rag.py --k 1 && uv run python evaluate_run.py --name k1
uv run python compare_runs.py k3 k1     # metric deltas, flags drops
uv run streamlit run dashboard.py
```

## Project layout
```
rag/            file_reader, indexing, prompts, schemas, agent
data/           eval_dataset.jsonl (20 golden Q&A, incl. one the PDF can't answer)
runs/<name>/    config, results, evaluated scores, summary
single_tests/   one metric, one example each
NOTES.md        what each metric means and design notes
```

## Credit
Built while following [Mohamad Hachem's LLM Evaluation System tutorial](https://github.com/Mohamad-Hachem/LLM_Evaluation_System). Changes from the tutorial are listed in [NOTES.md](NOTES.md#what-i-changed-from-the-tutorial-and-why).
