"""Step 3: a LangChain agent that searches the PDF, then answers.

ask() returns the answer AND the exact chunks the retriever returned.
Evaluation needs the real retrieved chunks: faithfulness and context
relevancy are only meaningful if they are judged against what the
retriever actually found.
"""
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_openai import ChatOpenAI

from rag.indexing import get_vector_store
from rag.prompts import SYSTEM_PROMPT
from rag.schemas import Answer

CHAT_MODEL = "gpt-4o"


def ask(question: str, k: int = 3) -> dict:
    """Answer one question. k = how many chunks the retriever returns."""
    retrieved: list[str] = []

    @tool
    def search_pdf(query: str) -> str:
        """Search the PDF and return the passages most relevant to the query."""
        docs = get_vector_store().similarity_search(query, k=k)
        chunks = [doc.page_content for doc in docs]
        retrieved.extend(chunks)  # record what was really retrieved
        return "\n\n".join(chunks)

    agent = create_agent(
        model=ChatOpenAI(model=CHAT_MODEL, temperature=0),
        tools=[search_pdf],
        system_prompt=SYSTEM_PROMPT,
        response_format=Answer,
    )
    result = agent.invoke({"messages": [HumanMessage(content=question)]})

    # The agent may search more than once; keep each chunk once, in order.
    unique_chunks = list(dict.fromkeys(retrieved))
    return {"answer": result["structured_response"].answer, "retrieval_context": unique_chunks}


if __name__ == "__main__":
    print(ask("What do penguins eat?"))
