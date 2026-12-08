from typing import Any

from services.tools import TOOLS_REGISTRY, ToolName, ToolResult


async def execute_tool_call(
        tool_name: ToolName,
        arguments: dict[str, Any]
) -> ToolResult:
    tool_function = TOOLS_REGISTRY[tool_name]
    return await tool_function(**arguments)
