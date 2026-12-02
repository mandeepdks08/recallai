import json
import logging
from typing import Any, AsyncIterator, Union, Optional
from uuid import uuid4

from openai.types.responses import ResponseStreamEvent, ResponseUsage

from data_classes.conversation_summary import ConversationSummary
from data_classes.llm_usage import LLMUsage
from prompts import SYSTEM_PROMPT
from rest_models.llm_models import ToolDecisionResponse
from rest_models.query import QueryRequest

from services.conversations import fetch_conversation_history_or_raise, store_conversation_turn, \
    create_conversation_summary_doc, update_conversation_summary, update_conversation_summary_last_activity, \
    fetch_conversation_summary
from services.llm_client import llm_client
from services.tools import AVAILABLE_TOOLS
from services.tools_executor import execute_tool_call

logger = logging.getLogger(__name__)

def _initialize_messages(
        user_query: str,
        conversation_history: list[dict[str, Any]],
        conversation_summary: Optional[ConversationSummary]
) -> list[dict[str, Any]]:
    messages = []
    if conversation_summary and conversation_summary.summary:
        messages.append({
            "role": "user",
            "content": f"Conversation summary - \n{conversation_summary.summary}"
        })
    for history in conversation_history:
        messages.append({
            "role": "user",
            "content": history["user_query"]
        })
        messages.append({
            "role": "assistant",
            "content": history["agent_response"]
        })
    messages.append({
        "role": "user",
        "content": user_query
    })
    return messages

def _update_messages_with_tool_call_result(
        messages: list[dict[str, Any]],
        tool_call: ToolDecisionResponse,
        tool_call_result: Union[dict[str, Any], list[dict[str, Any]]]
):
    tool_name = tool_call.name
    tool_call_arguments = tool_call.arguments
    messages.append({
        "type": "function_call",
        "call_id": tool_call.call_id,
        "name": tool_name,
        "arguments": json.dumps(tool_call_arguments)
    })
    messages.append({
        "type": "function_call_output",
        "call_id": tool_call.call_id,
        "output": json.dumps(tool_call_result)
    })

async def _query_response_llm_call(
        messages: list[dict[str, Any]]
) -> AsyncIterator[ResponseStreamEvent]:
    return await llm_client.get_response(
        instructions=SYSTEM_PROMPT,
        input=messages,
        stream=True
    )

async def _tool_call_decision_llm_call(
        messages: list[dict[str, Any]],
) -> tuple[list[ToolDecisionResponse], ResponseUsage]:
    llm_response = await llm_client.get_response(
        instructions=SYSTEM_PROMPT,
        input=messages,
        tools=AVAILABLE_TOOLS,
        store=False,
    )
    tool_calls = [
        ToolDecisionResponse(
            id=item.id,
            call_id=item.call_id,
            type=item.type,
            name=item.name,
            arguments=item.arguments
        )
        for item in llm_response.output if item.type == "function_call"
    ]
    return tool_calls, llm_response.usage


async def _update_elasticsearch(
        conversation_id: str,
        conversation_history: list[dict[str, Any]],
        user_query: str,
        agent_response: str,
        model: str,
        llm_usage: LLMUsage
):
    # Create the user-agent turn record
    turn_number = (conversation_history[-1]["turn_number"] + 1) if conversation_history else 1
    await store_conversation_turn(
        conversation_id,
        turn_number,
        user_query,
        agent_response,
        model,
        llm_usage
    )

    # Update conversation summary index
    if turn_number == 1:
        await create_conversation_summary_doc(
            conversation_id,
            user_query
        )
    elif turn_number % 5 == 0:
        history = conversation_history.copy()
        history.append({
            "user_query": user_query,
            "agent_response": agent_response,
            "turn_number": turn_number
        })
        await update_conversation_summary(
            conversation_id,
            history
        )
    else:
        await update_conversation_summary_last_activity(conversation_id)


async def answer_query(request: QueryRequest):
    query = request.query
    conversation_id = request.conversation_id
    llm_usage = LLMUsage()
    conversation_history = []
    model = "gpt-6-luna"

    if conversation_id:
        conversation_history = await fetch_conversation_history_or_raise(conversation_id)
        logger.info(
            f"""Conversation history fetched for conversation id {conversation_id}, 
            history size: {len(conversation_history)}"""
        )
    else:
        conversation_id = str(uuid4())
        logger.info(f"Conversation id created: {conversation_id}")

    conversation_summary = await fetch_conversation_summary(conversation_id) if conversation_history else None
    messages = _initialize_messages(query, conversation_history, conversation_summary)

    agent_iterations = 0
    source_documents = set()
    while True:
        tool_calls, usage = await _tool_call_decision_llm_call(messages)
        llm_usage.update(usage)
        for tool_call in tool_calls:
            tool_call_result = await execute_tool_call(tool_call.name, tool_call.arguments)
            if isinstance(tool_call_result, dict) and "source_documents" in tool_call_result:
                source_documents.update(tool_call_result["source_documents"])
            _update_messages_with_tool_call_result(messages, tool_call, tool_call_result)
        agent_iterations += 1
        if agent_iterations == 3 or not tool_calls:
            break

    logger.info(f"Agent iterations: {agent_iterations}")
    response_stream = await _query_response_llm_call(messages)

    agent_response = ""
    async for event in response_stream:
        event_type = event.type
        if event_type == "response.output_text.delta":
            agent_response += event.delta
            yield f"data: {json.dumps({'content': event.delta})}\n\n"
        elif event_type == "response.completed":
            usage = event.response.usage
            if usage:
                llm_usage.update(usage)

    yield f"""data: {json.dumps({
        'status': 'completed',
        'conversation_id': conversation_id,
        'source_documents': list(source_documents) if source_documents else []
    })}\n\n"""

    await _update_elasticsearch(
        conversation_id,
        conversation_history,
        query,
        agent_response,
        model,
        llm_usage
    )

