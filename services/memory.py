import json
from datetime import datetime, timezone
from typing import Any, Optional, Union
from uuid import uuid4

from data_classes.memory import Memory
from prompts import MEMORY_EXTRACTION_PROMPT, SYSTEM_PROMPT
from services.elasticsearch_client import es_client
from services.embedder import embedding_model
from services.llm_client import llm_client
from utils.datetime_utils import to_datetime_object

MEMORIES_INDEX = "recallai-memories"


def _create_messages(
        user_query: str,
        agent_response: str
) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": user_query},
        {"role": "assistant", "content": agent_response}
    ]

def _create_messages_to_update_memory(
        user_query: str,
        agent_response: str,
        fetched_memories: list[Memory]
) -> list[dict[str, Any]]:
    memories = [
        {"_id": memory._id, "memory": memory.memory}
        for memory in fetched_memories
    ]
    messages = _create_messages(user_query, agent_response)
    messages.append({
        "role": "user",
        "content": f"Existing memories - {json.dumps(memories)}"
    })
    return messages


async def _create_memory_documents(
        memories: list[dict[str, Any]],
        turn_id: str
) -> list[Memory]:
    now = datetime.now(timezone.utc)
    return [
        Memory(
            _id=None,
            memory=memory_dict["memory"],
            source_turn_id=turn_id,
            embedding=(await embedding_model.encode_query(memory_dict["memory"])).tolist(),
            created_at=now,
            update_at=now
        )
        for memory_dict in memories
    ]


async def create_or_update_memories(
        user_query: str,
        agent_response: str,
        turn_id: str,
        fetched_memories: list[Memory]
):
    messages = _create_messages_to_update_memory(user_query, agent_response, fetched_memories)
    llm_response = await llm_client.get_response(
        instructions=f"{SYSTEM_PROMPT}\n\n{MEMORY_EXTRACTION_PROMPT}",
        input=messages
    )
    output_dict = json.loads(llm_response.output_text)
    updates = output_dict.get("update", [])
    new = output_dict.get("new", [])
    now = datetime.now(timezone.utc)
    for item in updates:
        await es_client.update_document(
            index="recallai-memories",
            document_id=item["_id"],
            updates={
                "memory": item["memory"],
                "source_turn_id": turn_id,
                "embedding": (await embedding_model.encode_query(item["memory"])).tolist(),
                "updated_at": now
            }
        )

    if new:
        memory_es_documents = await _create_memory_documents(new, turn_id)
        await es_client.create_memories(memory_es_documents)



async def create_memory(
        user_query: str,
        agent_response: str,
        turn_id: str,
):
    messages = _create_messages(user_query, agent_response)
    llm_response = await llm_client.get_response(
        instructions=f"{SYSTEM_PROMPT}\n\n{MEMORY_EXTRACTION_PROMPT}",
        input=messages
    )
    output_dict = json.loads(llm_response.output_text)
    if output_dict.get("new", []):
        memory_es_documents = await _create_memory_documents(output_dict["new"], turn_id)
        await es_client.create_memories(memory_es_documents)


async def update_memory(
        user_query: str,
        agent_response: str,
        turn_id: str,
        fetched_memories: Optional[list[Memory]]
):
    if fetched_memories:
        await create_or_update_memories(user_query, agent_response, turn_id, fetched_memories)
    else:
        await create_memory(user_query, agent_response, turn_id)


async def create_memories_tool(
        memories: list[str],
        turn_id: str,
) -> dict[str, Any]:
    es_documents = []
    now = datetime.now(timezone.utc)
    for memory in memories:
        es_documents.append(
            Memory(
                _id=str(uuid4()),
                memory=memory,
                source_turn_id=turn_id,
                embedding=(await embedding_model.encode_query(memory)).tolist(),
                created_at=now,
                update_at=now
            )
        )
    await es_client.create_memories(es_documents)
    return {"result": "success"}


async def update_memories_tool(
        updated_memories: list[dict[str, Any]],
        turn_id: str
) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    for item in updated_memories:
        await _update_memory_document(item["_id"], item["updated_memory"], turn_id, now)
    return {"result": "success"}


async def _update_memory_document(
        memory_id: str,
        memory: str,
        source_turn_id: str,
        updated_at: datetime,
        *,
        refresh: bool = False
) -> None:
    embedding = await embedding_model.encode_query(memory)
    await es_client.update_document(
        index=MEMORIES_INDEX,
        document_id=memory_id,
        updates={
            "memory": memory,
            "source_turn_id": source_turn_id,
            "embedding": embedding.tolist(),
            "updated_at": updated_at
        },
        refresh=refresh
    )


async def update_user_memory(memory_id: str, memory: str) -> None:
    await _update_memory_document(
        memory_id, memory, "<user_updated>", datetime.now(timezone.utc), refresh=True
    )


async def delete_memories(memory_id: Optional[str] = None) -> None:
    if memory_id is not None:
        await es_client.delete_document(MEMORIES_INDEX, memory_id)
        return

    await es_client.refresh_indices([MEMORIES_INDEX])
    await es_client.delete_documents(index=MEMORIES_INDEX, query={"match_all": {}})


async def search_memories_tool(
        search_query: str
) -> Union[list[Memory], None]:
    query_embedding = await embedding_model.encode_query(search_query)
    es_response = await es_client.knn_search(
        embedding=query_embedding.tolist(),
        index="recallai-memories"
    )
    hits = es_response["hits"]["hits"]
    if hits:
        memories = []
        for hit in hits:
            source = hit["_source"]
            memories.append(
                Memory(
                    _id=hit["_id"],
                    memory=source["memory"],
                    embedding=None,
                    source_turn_id=source["source_turn_id"],
                    created_at=to_datetime_object(source["created_at"]),
                    update_at=to_datetime_object(source["updated_at"])
                )
            )
        return memories
    return None


async def list_memories() -> dict[str, list[dict[str, str]]]:
    return {
        "memories": [
            {
                "_id": hit["_id"],
                "memory": hit["_source"]["memory"],
                "updated_at": hit["_source"]["updated_at"]
            }
            async for hit in es_client.iter_memory_hits()
        ]
    }
