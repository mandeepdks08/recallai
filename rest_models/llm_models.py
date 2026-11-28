import json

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
        self.name = name
        self.arguments = json.loads(arguments)

