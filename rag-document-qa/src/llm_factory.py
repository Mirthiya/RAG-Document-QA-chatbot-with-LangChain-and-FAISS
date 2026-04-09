"""
llm_factory.py
──────────────
Factory that returns a configured LangChain LLM based on the provider
setting in .env. Supports OpenAI (GPT-4o-mini / GPT-4o) and
Google Gemini (gemini-1.5-flash / gemini-1.5-pro).

Adding a new provider:
  1. Install its LangChain integration package
  2. Add a builder function below
  3. Register it in LLM_BUILDERS
"""

from langchain_core.language_models import BaseChatModel

from src.config import settings


def _build_openai() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0.2,          # Low temp → factual, grounded answers
        max_tokens=1024,
        streaming=True,           # Enables token streaming in Streamlit
    )


def _build_gemini() -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=0.2,
        max_output_tokens=1024,
        convert_system_message_to_human=True,
    )


# ── Registry ──────────────────────────────────────────────────────────────────
LLM_BUILDERS = {
    "openai": _build_openai,
    "gemini": _build_gemini,
}


def get_llm() -> BaseChatModel:
    """
    Return a configured LLM based on the LLM_PROVIDER env variable.

    Raises:
        ValueError: If the provider is not registered.
    """
    provider = settings.llm_provider

    if provider not in LLM_BUILDERS:
        supported = ", ".join(LLM_BUILDERS.keys())
        raise ValueError(
            f"Unknown LLM provider '{provider}'. "
            f"Set LLM_PROVIDER to one of: {supported}"
        )

    settings.validate()          # Check API key is present
    return LLM_BUILDERS[provider]()
