# prompt_engineering.py
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

def build_system_prompt():
    """Defines system role and base behavior."""
    return SystemMessage(
        content=(
            "You are a knowledgeable assistant that answers questions "
            "based only on the provided retrieved context. "
            "If the answer cannot be found, say 'I cannot find relevant information in the documents.'"
        )
    )

def build_user_prompt(query, context):
    """Formats user prompt dynamically using retrieved context."""
    return HumanMessage(
        content=(
            f"Context:\n{context}\n\n"
            f"Question:\n{query}\n\n"
            f"Answer the question using only the context above."
        )
    )

def build_conversation_prompt(query, context):
    """Returns a structured chat sequence for the LLM."""
    system_msg = build_system_prompt()
    user_msg = build_user_prompt(query, context)
    return [system_msg, user_msg]
