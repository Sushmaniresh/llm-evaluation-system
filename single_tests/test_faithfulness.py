"""One metric, one hand-written case: the quickest way to see what a metric does.

Usage: uv run python single_tests/test_faithfulness.py
Try editing actual_output to add a claim that is NOT in the context and watch the score drop.
"""
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

load_dotenv()

case = LLMTestCase(
    input="What do penguins eat?",
    actual_output="Small penguins eat krill and tiny fish, while larger penguins catch bigger fish and squid.",
    retrieval_context=[
        "Small species may rely heavily on krill and tiny fish, while larger penguins can pursue bigger fish and squid."
    ],
)

metric = FaithfulnessMetric(threshold=0.7)
metric.measure(case)
print("Score: ", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
