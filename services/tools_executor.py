from typing import Any, Union

from services.tools import TOOLS_REGISTRY


async def execute_tool_call(
        tool_name: str,
        arguments: dict[str, Any]
) -> Union[dict[str, Any], list[dict[str, Any]]]:
    tool_function = TOOLS_REGISTRY[tool_name]
    return await tool_function(**arguments)