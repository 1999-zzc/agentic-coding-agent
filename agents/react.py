"""复用官方图构造函数；自研部分仅负责边界与实验约束。"""

from typing import Any, cast

from deepagents import create_deep_agent
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from algorithms.react import SYSTEM_PROMPT, ReActBoundary
from configs.settings import Settings


def build_agent(
    model: BaseChatModel,
    tools: list[BaseTool],
    settings: Settings,
    *,
    budget: Any = None,
    allowed_tools: set[str] | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> Any:
    boundary = ReActBoundary(
        allowed_tools if allowed_tools is not None else {t.name for t in tools},
        settings.max_model_calls,
        settings.max_tool_calls,
        budget=budget,
        strict=budget is not None,
    )
    return create_deep_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        # 官方要求保留 read_file；执行边界会将其隐藏并拒绝调用。
        # 默认 StateBackend 仅保存图内状态，不连接宿主文件系统。
        middleware=[cast(Any, FilesystemMiddleware(tools=["read_file"])), boundary],
    )
