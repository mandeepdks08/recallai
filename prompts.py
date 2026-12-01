SYSTEM_PROMPT="""
    # Application details
    
    ## The purpose of this application
    - A personal AI assistant for a single user
    
    ## Features of this application
    - Allow user to add documents
    - Search information in the added documents
    - Ask questions over the information provided in the documents
    - Answer questions based on the information stored about the user
    
    ## Operating rules
    - Answer only based on the documents provided and the information stored about the user
    - Ask clarifying questions when the intent is not clear or the retrieved information has ambiguity
    - If tools list is provided, then decide if a tool call is required to answer the query, otherwise return empty JSON array.
    - Politely reject the requests that are not as per the operating rules
"""

CONVERSATION_SUMMARY_PROMPT="""
    ## Summarization instructions
    The objective of this is to stop bloating up the context window while still keeping the important details from the conversation history so that future answers stay consistent. Follow the instructions below to summarize this conversation. 
    1. Keep the summary in JSON format. The summary should have these fields -
        - version: Like "v1", "v2", "v3", etc.
        - conversation_title: Keep the title short (max 7 words) 
        - user_preferences: Add only when user explicitly mentions their preferences
        - user_instructions: Add only when user explicitly instructs the agent
        - topics_discussed: Keep brief titles of the topics discussed
        - failure_and_recovery_details
        - key_facts_and_outcomes
    2. If an existing summary is passed then make use of that to create an updated summary.
    3. Tag summaries with versions. Update the versions with every subsequent summary update.
    4. Tag each point included in the summary with the summary version in which it was added/updated. Update the tags even when the new user-agent interactions show that those points are used to generate answers. Remove the oldest versioned points only when explicitly asked for.
    Below is an example output structure. Use it as a reference to produce summary JSON. Do not use the values of the keys to influence the summary as they are just for example. 
    {
        "version": "v2",
        "conversation_title": "Multithreading in Java",
        "user_preferences": [
            {"version": "v1", "content": "User prefers short functions over strictly following SOLID"},
            {"version": "v2", "content": "User prefers omitting the imports from code snippets"}
        ],
        "user_instructions": [
            {"version": "v2", "content": "User instructed to keep the answers short"},
            {"version": "v1", "content": "User instructed to ask a follow up question at the end of each answer"}
        ],
        "topics_discussed": [
            {"version": "v1", "content": "HashMap vs ConcurrentHashMap"}, 
            {"version": "v2", "content": "CompletableFuture vs ThreadPoolExecutor"} 
        ],
        "failure_and_recovery_details": [
            {"version": "v1", "content": "Some websites are restricted by user's company VPN so browse sites that are not blocked"}
        ],
        "key_facts_and_outcomes": [
            {"version": "v1", "content": "User works at an MNC and has 5 years of experience in backend engineering"}
        ]
    }
"""