import json
import logging
from typing import Any, AsyncIterator, Optional
from uuid import uuid4

from openai.types.responses import ResponseStreamEvent, ResponseUsage

from data_classes.conversation_summary import ConversationSummary
from data_classes.conversation_turn import ConversationTurn
from data_classes.llm_usage import LLMUsage
from data_classes.request_context import RequestContext
from prompts import SYSTEM_PROMPT
from rest_models.llm_models import ToolDecisionResponse
from rest_models.query import QueryRequest

from services.conversations import fetch_conversation_history_or_raise, store_conversation_turn, \
    create_conversation_summary_doc, update_conversation_summary, update_conversation_summary_last_activity, \
    fetch_conversation_summary
from services.llm_client import llm_client
from services.tools import AVAILABLE_TOOLS, TOOL_OUTPUT_NORMALIZERS, TOOL_RESULT_PROCESSORS, ToolResult
from services.tools_executor import execute_tool_call

logger = logging.getLogger(__name__)

def _initialize_messages(
        user_query: str,
        turn_id: str,
        conversation_history: list[ConversationTurn],
        conversation_summary: Optional[ConversationSummary]
) -> list[dict[str, Any]]:
    messages = [{
        "role": "developer",
        "content": f"Current conversation turn ID - {turn_id}"
    }]
    if conversation_summary and conversation_summary.summary:
        messages.append({
            "role": "user",
            "content": f"Conversation summary - \n{conversation_summary.summary}"
        })
    for history in conversation_history:
        messages.append({
            "role": "user",
            "content": history.user_query
        })
        messages.append({
            "role": "assistant",
            "content": history.agent_response
        })
    messages.append({
        "role": "user",
        "content": user_query
    })
    return messages

def process_tool_call_result(
        request_context: RequestContext,
        tool_call: ToolDecisionResponse,
        tool_call_result: ToolResult
) -> None:
    messages = request_context.messages
    tool_name = tool_call.name
    tool_call_arguments = tool_call.arguments
    normalizer = TOOL_OUTPUT_NORMALIZERS.get(tool_name)
    output = normalizer(tool_call_result) if normalizer is not None else tool_call_result
    messages.append({
        "type": "function_call",
        "call_id": tool_call.call_id,
        "name": tool_name,
        "arguments": json.dumps(tool_call_arguments)
    })
    messages.append({
        "type": "function_call_output",
        "call_id": tool_call.call_id,
        "output": json.dumps(output)
    })

    processor = TOOL_RESULT_PROCESSORS.get(tool_name)
    if processor is not None:
        processor(request_context, tool_call_result)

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
        turn_id: str,
        conversation_id: str,
        conversation_history: list[ConversationTurn],
        user_query: str,
        agent_response: str,
        model: str,
        llm_usage: LLMUsage,
):
    # Create the user-agent turn record
    turn_number = (conversation_history[-1].turn_number + 1) if conversation_history else 1
    conversation_turn = await store_conversation_turn(
        turn_id,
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
        await update_conversation_summary(
            conversation_id,
            [*conversation_history, conversation_turn]
        )
    else:
        await update_conversation_summary_last_activity(conversation_id)

async def build_request_context(request: QueryRequest) -> RequestContext:
    query = request.query
    conversation_id = request.conversation_id
    turn_id = str(uuid4())
    conversation_history: list[ConversationTurn] = []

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
    messages = _initialize_messages(query, turn_id, conversation_history, conversation_summary)

    return RequestContext(
        user_query=query,
        conversation_id=conversation_id,
        turn_id=turn_id,
        conversation_history=conversation_history,
        conversation_summary=conversation_summary,
        messages=messages,
        llm_usage=LLMUsage()
    )

async def answer_query(request: QueryRequest):
    model = "gpt-6-luna"
    request_context = await build_request_context(request)

    agent_iterations = 0
    while True:
        tool_calls, usage = await _tool_call_decision_llm_call(request_context.messages)
        request_context.update_llm_usage(usage)
        for tool_call in tool_calls:
            tool_call_result = await execute_tool_call(tool_call.name, tool_call.arguments)
            process_tool_call_result(request_context, tool_call, tool_call_result)
        agent_iterations += 1
        if agent_iterations == 5 or not tool_calls:
            break

    logger.info(f"Agent iterations: {agent_iterations}")
    response_stream = await _query_response_llm_call(request_context.messages)

    agent_response = ""
    async for event in response_stream:
        event_type = event.type
        if event_type == "response.output_text.delta":
            agent_response += event.delta
            yield f"data: {json.dumps({'content': event.delta})}\n\n"
        elif event_type == "response.completed":
            usage = event.response.usage
            if usage:
                request_context.update_llm_usage(usage)

    yield f"""data: {json.dumps({
        'status': 'completed',
        'conversation_id': request_context.conversation_id,
        'source_documents': list(request_context.source_documents)
    })}\n\n"""

    await _update_elasticsearch(
        turn_id=request_context.turn_id,
        conversation_id=request_context.conversation_id,
        conversation_history=request_context.conversation_history or [],
        user_query=request_context.user_query,
        agent_response=agent_response,
        model=model,
        llm_usage=request_context.llm_usage
    )

