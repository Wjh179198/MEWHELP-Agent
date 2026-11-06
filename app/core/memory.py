from langchain_core.messages import BaseMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately


def trim_history(message: list[BaseMessage], max_tokens: int) -> list[BaseMessage]:
    """会话历史裁剪"""
    return trim_messages(
        strategy="last",
        max_tokens=max_tokens,
        token_counter=count_tokens_approximately,
        message=message,
        start_on="human",
        allow_partial=False,
    )