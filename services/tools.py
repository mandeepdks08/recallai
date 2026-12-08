from typing import Any, Awaitable, Callable, Literal, Union

from data_classes.memory import Memory
from data_classes.request_context import RequestContext
from services.documents_search import search_documents_tool
from services.memory import create_memories_tool, search_memories_tool, update_memories_tool

ToolName = Literal["search_documents_tool", "search_memories_tool", "create_memories_tool", "update_memories_tool"]
ToolResult = Union[dict[str, Any], list[Memory], None]


TOOLS_REGISTRY: dict[ToolName, Callable[..., Awaitable[ToolResult]]] = {
    "search_documents_tool": search_documents_tool,
    "search_memories_tool": search_memories_tool,
    "create_memories_tool": create_memories_tool,
    "update_memories_tool": update_memories_tool
}


def _normalize_search_memories_output(result: ToolResult) -> list[dict[str, Union[str, None]]]:
    if isinstance(result, list):
        return [{"_id": item._id, "memory": item.memory} for item in result]
    return []


TOOL_OUTPUT_NORMALIZERS: dict[ToolName, Callable[[ToolResult], Any]] = {
    "search_memories_tool": _normalize_search_memories_output
}


def _process_search_documents_result(context: RequestContext, result: ToolResult) -> None:
    if isinstance(result, dict) and result.get("source_documents"):
        context.source_documents.update(result["source_documents"])


def _process_search_memories_result(context: RequestContext, result: ToolResult) -> None:
    if isinstance(result, list) and result:
        context.memories.extend(result)


TOOL_RESULT_PROCESSORS: dict[ToolName, Callable[[RequestContext, ToolResult], None]] = {
    "search_documents_tool": _process_search_documents_result,
    "search_memories_tool": _process_search_memories_result
}

AVAILABLE_TOOLS = [
    {
        "type": "function",
        "name": "search_documents_tool",
        "description": "Perform a RAG retrieval over the indexed documents to find chunks related to the user query",
        "parameters": {
            "type": "object",
            "properties": {
                "retrieval_query": {
                    "type": "string",
                    "description": "Raw user query or re-written user query to perform vector search over the indexed documents"
                }
            },
            "required": ["retrieval_query"]
        }
    },
    {
        "type": "function",
        "name": "search_memories_tool",
        "description": "Search and retrieve relevant long term memories for the given query",
        "parameters": {
            "type": "object",
            "properties": {
                "search_query": {
                    "type": "string",
                    "description": "Raw user query or re-written user query to perform vector search over the indexed memories"
                }
            },
            "required": ["search_query"]
        }
    },
    {
        "type": "function",
        "name": "create_memories_tool",
        "description": "Save new long-term memories associated with the current conversation turn.",
        "parameters": {
            "type": "object",
            "properties": {
                "memories": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "New memory texts to save."
                },
                "turn_id": {
                    "type": "string",
                    "description": "Current conversation turn ID provided in the developer message."
                }
            },
            "required": ["memories", "turn_id"],
            "additionalProperties": False
        }
    },
    {
        "type": "function",
        "name": "update_memories_tool",
        "description": "Replace the text of existing long-term memories returned by memory search.",
        "parameters": {
            "type": "object",
            "properties": {
                "updated_memories": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "_id": {"type": "string", "description": "Memory ID returned by search_memories_tool."},
                            "updated_memory": {"type": "string", "description": "Replacement memory text."}
                        },
                        "required": ["_id", "updated_memory"],
                        "additionalProperties": False
                    }
                },
                "turn_id": {
                    "type": "string",
                    "description": "Current conversation turn ID provided in the developer message."
                }
            },
            "required": ["updated_memories", "turn_id"],
            "additionalProperties": False
        }
    }
]
