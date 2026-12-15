from pydantic import BaseModel, Field


class Answer(BaseModel):
    """Structured output: forcing this shape makes the agent's answer easy to test."""

    answer: str = Field(description="The answer to the user's question")
