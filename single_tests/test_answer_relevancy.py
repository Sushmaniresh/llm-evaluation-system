"""Answer relevancy: does the answer actually address the question? (no context needed)"""
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

load_dotenv()

case = LLMTestCase(
    input="Why can't penguins fly?",
    actual_output="Penguin wings evolved into stiff flippers built for swimming, so they cannot fly.",
)

metric = AnswerRelevancyMetric(threshold=0.7)
metric.measure(case)
print("Score: ", metric.score)
print("Reason:", metric.reason)
