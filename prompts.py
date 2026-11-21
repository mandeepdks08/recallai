APPLICATION_DETAILS_PROMPT="""
    This is an application that acts like a user's personal AI Agent. The user provides information about themselves or 
    related to them in the form of text, markdown, or text-only pdf files. We perform a RAG ingestion pipeline on them 
    and store in our vector database. The user can then ask queries over the data they provided.
    When user sends a query, it could either be answered using the user's query itself, or with the conversation 
    history, or by performing RAG retrieval to find relevant chunks, or by asking clarifying questions in case 
    conflicting information is present, or it cannot be answered. All queries should be answered by strictly following 
    this criteria.
"""

RAG_DECISION_PROMPT="""
    Given user's current query and conversation history. Decide if the query can be answered with this data itself. If
    not then check if RAG retrieval would help. In case yes then respond with the JSON structure below.
    {
        "action": "retrieve",
        "retrieval_query": ""
    }
    The "retrieval_query" is the the query formed using the user's current query and the conversation history. Queries
    can be categorized as standalone or context-dependent. For example, "How much did I score in class 12th boards?" is
    a standalone query. If the user then asks "And how much in English?", this is context-dependent query because by 
    looking at the conversation history we can say that the user is asking for the marks he/she scored in English in
    class 12th boards. For context-dependent queries we need to formulate the retrieval query using the conversation 
    history and the current query so that retrieval works accurately.
    If RAG retrieval is not needed, keep the action value as "stream_response". 
"""

STREAM_RESPONSE_PROMPT = """
    Structure of the request body -
    {
        "query": String,
        "sources": Array[String],
        "history": [{"user_query": String, "agent_response": String, "turn_number": Integer}]
    }
    The user's current query is present in the "query" field. The value is of type string. 
    The information retrieved through RAG retrieval is present in "sources" field. The value is a list of strings.
    Conversation history is present in "history" field. The value is a list of objects where each object has 
    "user_query", "agent_response", and "turn_number" field. "turn_number" field tells the ordering between user-agent 
    turns. Higher value means the turn is recent, lower value means the turn is old.     
"""

CONVERSATION_SUMMARY_PROMPT="""
    Given the user-agent interactions and the current summary of this conversation. You have to create updated summary
    and decide appropriate short title (max 7 words) of the conversation and return the response in the following JSON 
    structure. Note that during the first interaction of the conversation you will receive only one user-agent 
    interaction pair, and an empty summary. Post that you will receive last five interaction pairs along with the 
    current summary.   
    Response structure -
    {
        "title": "",
        "summary": ""
    }
"""