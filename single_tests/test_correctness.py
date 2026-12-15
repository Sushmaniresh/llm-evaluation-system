"""Correctness with GEval: an LLM judge compares the answer to the expected answer
using criteria written in plain English."""
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from dotenv import load_dotenv

load_dotenv()

case = LLMTestCase(
    input="How do emperor penguins keep their egg warm?",
    actual_output="They hold the egg on their feet under a warm fold of skin.",
    expected_output="They balance a single egg on their feet beneath a warm fold of skin.",
)

metric = GEval(
    name="Correctness",
    criteria="Determine whether the actual output is factually correct compared to the expected output.",
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    threshold=0.7,
)
metric.measure(case)
print("Score: ", metric.score)
print("Reason:", metric.reason)
