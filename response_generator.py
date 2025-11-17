from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from prompt import build_conversation_prompt
from retrieval import parallel_runnable, combine_runnable


#For generating answers depending on intent type.

async def generate_generic_response(query: str, model: ChatGroq):
    """Generate response for casual/generic conversation."""
    prompt = ChatPromptTemplate.from_template("""
You are a friendly AI assistant having a casual conversation.
Keep your tone natural and engaging.

User: {query}
""")
    conversation = prompt.format(query=query)
    response = model.invoke(conversation)
    return response.content

#=============was not in use if defined manually at main.py===================
# async def generate_task_response(query: str, retrieved_docs: str, model: ChatGroq):
#     """Generate knowledge-grounded response using retrieved context."""
#     prompt = ChatPromptTemplate.from_template("""
# You are a knowledgeable assistant.
# Answer the user's question using the retrieved context below.

# Context:
# {retrieved_docs}

# User query:
# {query}

# If the context is irrelevant, respond using your general knowledge.
# """)
#     conversation = prompt.format(retrieved_docs=retrieved_docs, query=query)
#     response = model.invoke(conversation)
#     return response.content
#===============================================================

#=============define some part of else statemet here from main.py use this function in main.py=============
async def generate_task_response(query: str, retrieval_result, model: ChatGroq):
    """
    Generate knowledge-grounded response using multi-retriever top chunks.
    - retrieval_result: output from parallel_runnable
    - model: ChatGroq instance
    """
    # Combine top-1 chunks from crossencoder, BM25, rankfusion
    # final_context = combine_runnable.invoke(retrieval_result)
    final_context = await combine_runnable.ainvoke(retrieval_result)
    
    # Build system + user message prompt
    conversation = build_conversation_prompt(query, final_context)
    
    # Call LLM
    response_obj = model.invoke(conversation)
    return response_obj.content

