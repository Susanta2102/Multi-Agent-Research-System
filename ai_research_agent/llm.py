"""LLM provider abstraction - supports Gemini and Groq."""

from langchain_core.language_models.chat_models import BaseChatModel

from ai_research_agent.config import Settings, get_settings


def get_llm(temperature: float = 0.3, settings: Settings | None = None) -> BaseChatModel:
    """Get the configured LLM instance.

    Supports multiple providers for flexibility and fallback.

    Args:
        temperature: LLM temperature setting.
        settings: Optional settings override.

    Returns:
        A LangChain chat model instance.
    """
    if settings is None:
        settings = get_settings()

    provider = settings.llm_provider.lower()

    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=temperature,
        )
    else:  # Default: gemini
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=temperature,
        )
