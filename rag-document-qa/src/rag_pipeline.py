"""
rag_pipeline.py
───────────────
Core RAG pipeline wiring:
  - Custom prompt templates (system + human)
  - ConversationalRetrievalChain (multi-turn memory)
  - Source document citation extraction
  - Streaming-compatible interface
"""

from typing import Dict, List, Tuple

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.language_models import BaseChatModel

from src.llm_factory import get_llm


# ── Prompt Templates ──────────────────────────────────────────────────────────

SYSTEM_TEMPLATE = """You are an intelligent document assistant with expertise in \
answering questions based strictly on provided context.

Guidelines:
- Answer ONLY using information from the retrieved context below.
- If the answer is not in the context, say: "I couldn't find that information \
in the uploaded documents."
- Be concise, accurate, and well-structured.
- When relevant, cite the source document name.
- If the question is a follow-up, use the chat history to maintain continuity.

Retrieved Context:
─────────────────
{context}
─────────────────
"""

HUMAN_TEMPLATE = "{question}"

QA_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(SYSTEM_TEMPLATE),
    HumanMessagePromptTemplate.from_template(HUMAN_TEMPLATE),
])

CONDENSE_QUESTION_PROMPT_TEMPLATE = """Given the following conversation history \
and a follow-up question, rephrase the follow-up question as a standalone question \
that captures all necessary context. Do not answer — only rephrase.

Chat History:
{chat_history}

Follow-Up Question: {question}

Standalone Question:"""

from langchain.prompts import PromptTemplate

CONDENSE_PROMPT = PromptTemplate.from_template(CONDENSE_QUESTION_PROMPT_TEMPLATE)


# ── Pipeline Builder ──────────────────────────────────────────────────────────

def build_rag_chain(
    retriever: BaseRetriever,
    llm: BaseChatModel | None = None,
    memory_window: int = 6,
) -> ConversationalRetrievalChain:
    """
    Assemble a ConversationalRetrievalChain.

    Architecture:
        User Question
             │
             ▼
      [Condense Question]  ← uses chat history to produce standalone Q
             │
             ▼
      [FAISS Retriever]    ← MMR search → top-k relevant chunks
             │
             ▼
      [LLM + QA Prompt]   ← generates grounded answer
             │
             ▼
        Answer + Sources

    Args:
        retriever:     Configured vector store retriever.
        llm:           LangChain chat model (defaults to settings provider).
        memory_window: Number of past exchanges to keep in memory.

    Returns:
        Configured ConversationalRetrievalChain.
    """
    if llm is None:
        llm = get_llm()

    memory = ConversationBufferWindowMemory(
        k=memory_window,
        memory_key="chat_history",
        output_key="answer",
        return_messages=True,
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        condense_question_prompt=CONDENSE_PROMPT,
        condense_question_llm=llm,
        return_source_documents=True,
        verbose=False,
    )

    return chain


# ── Inference Helper ──────────────────────────────────────────────────────────

def ask(
    chain: ConversationalRetrievalChain,
    question: str,
) -> Tuple[str, List[Dict]]:
    """
    Run a question through the RAG chain.

    Args:
        chain:    The assembled ConversationalRetrievalChain.
        question: User's natural-language question.

    Returns:
        Tuple of:
          - answer (str): The LLM's grounded response.
          - sources (List[Dict]): Metadata dicts from retrieved chunks.
    """
    result = chain.invoke({"question": question})

    answer: str = result.get("answer", "")
    source_docs = result.get("source_documents", [])

    # De-duplicate sources by filename
    seen = set()
    sources = []
    for doc in source_docs:
        src = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "")
        key = f"{src}:{page}"
        if key not in seen:
            seen.add(key)
            sources.append({
                "source": src,
                "page": page,
                "preview": doc.page_content[:200].strip(),
            })

    return answer, sources


def clear_memory(chain: ConversationalRetrievalChain) -> None:
    """Reset conversation memory (start a new session)."""
    chain.memory.clear()
