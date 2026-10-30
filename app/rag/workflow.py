from typing import Literal
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from app.core.config import get_settings
from app.rag.state import AgentState, RouteDecision
from app.rag.vectorstore import get_retriever

settings = get_settings()


def llm():
    return ChatOpenAI(model=settings.openai_model, temperature=0, api_key=settings.openai_api_key)


def route_question(state: AgentState):
    decision = llm().with_structured_output(RouteDecision).invoke(state["question"])
    return {"source_used": decision.route}


def retrieve_kb(state: AgentState):
    docs = get_retriever().invoke(state["current_query"])
    return {"kb_docs": docs}


def generate_from_kb(state: AgentState):
    context = "\n\n".join(d.page_content for d in state["kb_docs"])
    answer = llm().invoke(f"Answer from KB:\n{context}\n\nQuestion: {state['question']}").content
    return {"answer": answer, "source_used": "private_kb"}

# web fallback and grading stage
