"""Factory for the DeepSeek chat model exposed through LangChain."""

from langchain_openai import ChatOpenAI

from rag.config.settings import Settings, get_settings


def create_deepseek_llm(settings: Settings | None = None) -> ChatOpenAI:
    """Create a DeepSeek-backed LangChain chat model.

    Supplying ``settings`` is useful for tests and dependency injection
    (依赖注入). Normal application code can omit it and use environment values.
    """

    app_settings = settings or get_settings()

    # ChatOpenAI 支持自定义 OpenAI-compatible API（OpenAI 兼容接口）地址。
    return ChatOpenAI(
        model=app_settings.deepseek_model,
        api_key=app_settings.deepseek_api_key,
        base_url=app_settings.deepseek_base_url,
        temperature=0.0,
    )

