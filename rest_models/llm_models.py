import json
from typing import cast, get_args

from services.tools import ToolName

class ToolDecisionResponse:

    def __init__(
            self,
            *,
            id: str,
            call_id: str,
            type: str,
            name: str,
            arguments: str
    ):
        self.id = id
        self.call_id = call_id
        self.type = type
        if name not in get_args(ToolName):
            raise ValueError(f"Unknown tool name: {name}")
        self.name = cast(ToolName, name)
        self.arguments = json.loads(arguments)

