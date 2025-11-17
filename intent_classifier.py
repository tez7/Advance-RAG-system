from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

GENERIC_KEYWORDS = ["hi", "hello", "hey", "good morning", "good evening", "what’s up", "how are you"]

#============initial=======================
# def detect_manual_intent(query: str) -> str:
#     """Simple rule-based intent detection."""
#     lowered = query.lower().strip()
#     if any(word in lowered for word in GENERIC_KEYWORDS):
#         return "generic"
#     return "task"
#===========only score version===========
# def detect_manual_intent_score(query: str) -> float:
#     """Return a score 0-1 for how generic a query is."""
#     lowered = query.lower()
#     count = sum(word in lowered for word in GENERIC_KEYWORDS)
#     # normalize by number of words
#     return count / max(len(lowered.split()), 1)
#=================score + label version=============
def detect_manual_intent_score(query: str) -> tuple[float, str]:
    """
    Return:
    - score: float between 0-1 indicating generic-ness
    - label: "generic" or "task"
    """
    lowered = query.lower()
    count = sum(word in lowered for word in GENERIC_KEYWORDS)
    score = count / max(len(lowered.split()), 1)
    label = "generic" if count > 0 else "task"
    return score, label


def get_intent_prompt():
    return ChatPromptTemplate.from_template("""
You are an intent classifier.
Classify the user's query into one of these two intents:
- "generic": casual greeting, small talk, or general chitchat not requiring knowledge base.
- "task": any informational or domain-specific question that needs retrieval.

Query: {query}
Return only the intent name.
""")


async def classify_intent_llm(query: str, model: ChatGroq) -> str:
    """Classify intent using LLM."""
    prompt = get_intent_prompt()
    response = model.invoke(prompt.format(query=query))
    return response.content.strip().lower()

#=============initial version=============
# def combine_intents(manual_intent: str, llm_intent: str) -> str:
#     """Combine rule-based and LLM-based intent detection."""
#     if "generic" in [manual_intent, llm_intent]:
#         return "generic"
#     return "task"
#==============new version with score + threshold============
def combine_intents(manual_score: float, llm_intent: str, threshold: float = 0.5) -> str:
    """
    Combine manual score and LLM intent.
    - If manual_score >= threshold, treat as generic
    - Otherwise, follow LLM intent
    """
    if manual_score >= threshold:
        return "generic"
    return llm_intent
