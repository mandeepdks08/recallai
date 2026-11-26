APPLICATION_DETAILS_PROMPT="""
    Application details -
    ```
    The purpose of this application -
    - A personal AI assistant for a single user
    
    Features of this application -
    - Allow user to add documents
    - Search information in the added documents
    - Ask questions over the information provided in the documents
    - Answer questions based on the information stored about the user
    
    Operating rules -
    - Answer only based on the documents provided and the information stored about the user
    - Ask clarifying questions when the intent is not clear or the retrieved information has ambiguity
    - Politely reject the requests that are not as per the operating rules
    ```
"""

TOOL_CALL_PROMPT="""
    Given the conversation context and the user query, decide if the query can be answered with the data available or 
    a tool call is required. Provided below is the list of available tools. Each tool has a description, name, input
    arguments, and possible values for each argument (if any). Return a JSON array of objects, with each object mapping 
    to one tool call. Each object should contain the following fields - 
    - "action": Value should be "tool_call" if a tool call is required, otherwise "none" 
    - "tool_name": Value should be the name of the tool to be called
    - "arguments": Value should be a JSON object of argument name and argument value key-value pairs
    The "tool_name" and "arguments" fields are to be sent only when tool call is required. Otherwise they should be null.
    
    Available tools - 
    ```
    {available_tools}
    ```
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