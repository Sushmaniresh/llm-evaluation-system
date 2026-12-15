"""Streamlit dashboard: compare every evaluated run in runs/.

Usage: uv run streamlit run dashboard.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

METRICS = ["answer_relevancy", "faithfulness", "context_relevancy", "correctness"]

st.set_page_config(page_title="LLM Evaluation Dashboard", layout="wide")
st.title("LLM Evaluation Dashboard")

run_dirs = sorted(p.parent for p in Path("runs").glob("*/summary.json"))
if not run_dirs:
    st.warning("No evaluated runs yet. Run run_rag.py, then evaluate_run.py.")
    st.stop()

# One row per run: average score per metric
rows = []
for d in run_dirs:
    s = json.loads((d / "summary.json").read_text())
    rows.append({"run": s["run"], "k": s["retriever_k"], **{m: s["metrics"][m]["mean"] for m in METRICS}})
summary = pd.DataFrame(rows).set_index("run")

st.subheader("Average score per run")
st.dataframe(summary.style.format({m: "{:.3f}" for m in METRICS}), use_container_width=True)
st.bar_chart(summary[METRICS])

# Drill into one run: which questions failed?
st.subheader("Inspect a run")
run = st.selectbox("Run", summary.index)
detail = pd.read_json(Path("runs") / run / "evaluated.jsonl", lines=True)
threshold = st.slider("Pass threshold", 0.0, 1.0, 0.7, 0.05)
detail["failed_metrics"] = detail[METRICS].apply(lambda r: ", ".join(m for m in METRICS if r[m] < threshold), axis=1)

failing = detail[detail["failed_metrics"] != ""]
st.write(f"{len(failing)} of {len(detail)} questions fail at least one metric")
st.dataframe(failing[["question", "actual_answer", "expected_answer", "failed_metrics"] + METRICS], use_container_width=True)
