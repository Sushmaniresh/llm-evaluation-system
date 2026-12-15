"""Contextual relevancy: were the retrieved chunks useful for the question?
The second chunk below is off-topic on purpose, so the score should drop."""
from deepeval.metrics import ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

load_dotenv()

case = LLMTestCase(
    input="What are the natural predators of penguins?",
    actual_output="Leopard seals, orcas, sharks, skuas and giant petrels.",
    retrieval_context=[
        "Natural predators include leopard seals, orcas, sharks, skuas, and giant petrels.",
        "Penguins regularly preen their feathers to keep them waterproof and properly aligned.",
    ],
)

metric = ContextualRelevancyMetric(threshold=0.7)
metric.measure(case)
print("Score: ", metric.score)
print("Reason:", metric.reason)
