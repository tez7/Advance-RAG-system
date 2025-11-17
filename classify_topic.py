
from typing import List, Tuple, Set
import re


# def classify_topic(filename: str) -> str:
#     """
#     Rudimentary filename-based topic classifier.
#     Replace or extend this with a more sophisticated classifier (LLM) if needed.
#     """
#     name = re.sub(r'[\W_]+', '', filename.lower())    
    
#     if any(k in name for k in ("blackhole", "wormhole", "solar", "sun", "planet", "space", "galaxy")):
#         return "space"
#     if any(k in name for k in ("merger", "acquisition", "acqu", "tax", "finance", "bank", "stock")):
#         return "finance"
#     if any(k in name for k in ("contract", "agreement", "policy", "terms")):
#         return "legal"
#     if any(k in name for k in ("health", "medical", "medicine", "doctor", "hospital")):
#         return "health"
#     if any(k in name for k in ("tech", "software", "computer", "ai", "machine learning", "ml")):
#         return "technology"
#     if any(k in name for k in ("education", "school", "university", "college", "learning")):
#         return "education"
#     return "general"

import re

def classify_topic(filename: str) -> str:
    name = re.sub(r'[\W_]+', '', filename.lower())
    
    space_keywords = ["blackhole", "wormhole", "solar", "sun", "planet", "space", "galaxy"]
    finance_keywords = ["merger", "acquisition", "acqu", "tax", "finance", "bank", "stock"]
    legal_keywords = ["contract", "agreement", "policy", "terms"]
    health_keywords = ["health", "medical", "medicine", "doctor", "hospital"]
    tech_keywords = ["tech", "software", "computer", "ai", "machinelearning", "ml"]
    edu_keywords = ["education", "school", "university", "college", "learning"]

    if any(k in name for k in space_keywords):
        return "space"
    elif any(k in name for k in finance_keywords):
        return "finance"
    elif any(k in name for k in legal_keywords):
        return "legal"
    elif any(k in name for k in health_keywords):
        return "health"
    elif any(k in name for k in tech_keywords):
        return "technology"
    elif any(k in name for k in edu_keywords):
        return "education"
    else:
        return "general"
