import asyncio
import numpy as np
from langchain_core.runnables import RunnableLambda
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer, util, CrossEncoder
from rank_bm25 import BM25Okapi

# Initialize cross-encoder for reranking (loaded once)
cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# -----------------------------
# 🧩 Retriever Functions
# -----------------------------

def dense_retriever(query, chroma_db, top_k=3, topic_filter=None):
    """Retrieve top-k documents using Chroma vector store with optional topic filtering."""
    search_kwargs = {"k": top_k}
    if topic_filter:
        search_kwargs["filter"] = {"topic": topic_filter}

    results = chroma_db.similarity_search_with_score(query, **search_kwargs)
    return [
        Document(
            page_content=doc.page_content,
            metadata={**doc.metadata, "score": score}
        )
        for doc, score in results
    ]


# # def bm25_retriever(query, corpus_texts, bm25_index, top_k=3, topic_filter=None, corpus_metadata=None):
# #     """BM25 retriever with optional topic filtering."""
# #     tokenized_query = query.lower().split()

# #     # Filter corpus indices by topic if provided
# #     if topic_filter and corpus_metadata:
# #         valid_indices = [
# #             i for i, meta in enumerate(corpus_metadata)
# #             if meta.get("topic") == topic_filter
# #         ]
# #     else:
# #         valid_indices = list(range(len(corpus_texts)))

# #     if not valid_indices:
# #         return []

# #     scores = bm25_index.get_scores(tokenized_query)
# #     filtered_scores = [(i, scores[i]) for i in valid_indices]
# #     top_indices = [i for i, _ in sorted(filtered_scores, key=lambda x: -x[1])[:top_k]]

# #     # return [
# #     #     Document(
# #     #         page_content=corpus_texts[i],
# #     #         metadata={"source": corpus_metadata[i].get("source", ""), "score": float(scores[i])}
# #     #         # error in metadata, If even one element of corpus_metadata is None — like this:
# #     #             # example:
# #     #             # corpus_metadata = [
# #     #             #                         {"source": "blackhole.pdf", "topic": "space"},
# #     #             #                         {"source": "sun.pdf", "topic": "space"},
# #     #             #                         None,   # maybe from a malformed doc
# #     #             #                         {"source": "2604.pdf", "topic": "general"}
# #     #             #                     ]
# #     #             # then when BM25 picks index 2 — boom 💥 NoneType not subscriptable.
# #     #             # error like - 'NoneType' object is not subscriptable
# #     #     )
# #     #     for i in top_indices
# #     # ]

# #     return [
# #         Document(
# #             page_content=corpus_texts[i],
# #             metadata={
# #                 "source": (corpus_metadata[i] or {}).get("source", "unknown"),
# #                 "topic": (corpus_metadata[i] or {}).get("topic", "general"),
# #                 "score": float(scores[i])
# #             }
# #         )
# #         for i in top_indices
# #     ]

# def bm25_retriever(query, corpus_texts, bm25_index, top_k=5, topic_filter=None, corpus_metadata=None):
#     """
#     BM25 retriever returning Document objects, consistent with other retrievers.
#     """
#     if corpus_metadata is None:
#         corpus_metadata = [{} for _ in range(len(corpus_texts))]

#     # --- Ensure metadata alignment ---
#     safe_metadata = []
#     for i in range(len(corpus_texts)):
#         meta = corpus_metadata[i] if i < len(corpus_metadata) and corpus_metadata[i] else {}
#         safe_metadata.append(meta)

#     # --- Compute scores ---
#     tokenized_query = query.lower().split()
#     scores = bm25_index.get_scores(tokenized_query)
#     ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

#     results = []
#     for i in ranked_indices[:top_k]:
#         meta = safe_metadata[i]
#         if topic_filter and meta.get("topic") != topic_filter:
#             continue
#         results.append(
#             Document(
#                 page_content=corpus_texts[i],
#                 metadata={
#                     "source": meta.get("source", "unknown"),
#                     "topic": meta.get("topic", "general"),
#                     "score": float(scores[i])
#                 }
#             )
#         )

#     return results



# async def crossencoder_retriever(query, chroma_db, topic_filter=None):
#     """Cross-encoder reranking on dense retriever results."""
#     candidates = dense_retriever(query, chroma_db, top_k=5, topic_filter=topic_filter)
#     if not candidates:
#         return []

#     pairs = [[query, doc.page_content] for doc in candidates]
#     loop = asyncio.get_event_loop()
#     scores = await loop.run_in_executor(None, lambda: cross_encoder.predict(pairs))

#     ranked_docs = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
#     for doc, s in ranked_docs:
#         doc.metadata["cross_score"] = float(s)
#     return [d for d, _ in ranked_docs[:3]]


# async def rankfusion_retriever(query, chroma_db, corpus_texts, bm25_index, topic_filter=None, corpus_metadata=None):
#     """Combine dense + BM25 using simple rank fusion."""
#     dense_results = dense_retriever(query, chroma_db, top_k=5, topic_filter=topic_filter)
#     bm25_results = bm25_retriever(query, corpus_texts, bm25_index, top_k=5, topic_filter=topic_filter, corpus_metadata=corpus_metadata)

#     all_docs = {doc.page_content: 0 for doc in dense_results + bm25_results}
#     for rank, doc in enumerate(dense_results):
#         all_docs[doc.page_content] += 1 / (60 + rank)
#     for rank, doc in enumerate(bm25_results):
#         all_docs[doc.page_content] += 1 / (60 + rank)

#     ranked = sorted(all_docs.items(), key=lambda x: x[1], reverse=True)
#     top_docs = [Document(page_content=d, metadata={"score": float(s)}) for d, s in ranked[:3]]
#     return top_docs


# def combine_chunks(inputs):
#     """
#     Combine top-1 chunk from each retriever (crossencode, bm25, rankfusion)
#     with deduplication by source + page.
#     """
#     # Helper: safely get top-1 document
#     def get_top1(key):
#         docs = inputs.get(key, [])
#         return docs[0] if docs else None

#     # Get top-1 from each
#     cross_doc = get_top1("crossencode")
#     bm25_doc = get_top1("bm25")
#     rank_doc = get_top1("rankfusion")

#     # Deduplicate by source + page
#     seen = set()
#     chunks = []

#     for doc in [cross_doc, bm25_doc, rank_doc]:
#         if doc is None:
#             continue

#         # Create unique key: source filename + page number
#         source = doc.metadata.get("source", "unknown")
#         page = doc.metadata.get("page", "0")
#         unique_key = f"{source}:{page}"

#         if unique_key not in seen:
#             seen.add(unique_key)
#             chunks.append(doc.page_content.strip())

#     # Join with double newline
#     return "\n\n".join(chunks).strip()

# combine_runnable = RunnableLambda(combine_chunks)

# # -----------------------------
# # ⚡ Parallel Retrieval Runner
# # -----------------------------
# async def parallel_retrieval(x):
#     topic_filter = x.get("topic_filter")
#     corpus_metadata = x.get("corpus_metadata")

#     cross_task = asyncio.create_task(crossencoder_retriever(x["query"], x["chroma_db"], topic_filter))
#     rank_task = asyncio.create_task(rankfusion_retriever(x["query"], x["chroma_db"], x["corpus_texts"], x["bm25_index"], topic_filter, corpus_metadata))

#     bm25 = bm25_retriever(x["query"], x["corpus_texts"], x["bm25_index"], topic_filter=topic_filter, corpus_metadata=corpus_metadata)
#     crossencode, rankfusion = await asyncio.gather(cross_task, rank_task)

#     return {
#         "crossencode": crossencode,
#         "bm25": bm25,
#         "rankfusion": rankfusion,
#         "query": x["query"]
#     }

# parallel_runnable = RunnableLambda(parallel_retrieval)



#----------

def bm25_retriever(query, corpus_texts, bm25_index, top_k=5, topic_filter=None, corpus_metadata=None):
    """
    BM25 retriever returning Document objects, consistent with other retrievers.
    """
    if corpus_metadata is None:
        corpus_metadata = [{} for _ in range(len(corpus_texts))]

    # --- Ensure metadata alignment ---
    safe_metadata = []
    for i in range(len(corpus_texts)):
        meta = corpus_metadata[i] if i < len(corpus_metadata) and corpus_metadata[i] else {}
        safe_metadata.append(meta)

    # --- Compute scores ---
    tokenized_query = query.lower().split()
    scores = bm25_index.get_scores(tokenized_query)
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    results = []
    for i in ranked_indices[:top_k]:
        meta = safe_metadata[i]
        if topic_filter and meta.get("topic") != topic_filter:
            continue
        results.append(
            Document(
                page_content=corpus_texts[i],
                metadata={
                    "source": meta.get("source", "unknown"),
                    "topic": meta.get("topic", "general"),
                    "score": float(scores[i])
                }
            )
        )

    return results



async def crossencoder_retriever(query, chroma_db, topic_filter=None):
    """Cross-encoder reranking on dense retriever results."""
    candidates = dense_retriever(query, chroma_db, top_k=5, topic_filter=topic_filter)
    if not candidates:
        return []

    pairs = [[query, doc.page_content] for doc in candidates]
    loop = asyncio.get_event_loop()
    scores = await loop.run_in_executor(None, lambda: cross_encoder.predict(pairs))

    ranked_docs = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    for doc, s in ranked_docs:
        doc.metadata["cross_score"] = float(s)
    return [d for d, _ in ranked_docs[:3]]


async def rankfusion_retriever(query, chroma_db, corpus_texts, bm25_index, topic_filter=None, corpus_metadata=None):
    """Combine dense + BM25 using simple rank fusion."""
    dense_results = dense_retriever(query, chroma_db, top_k=5, topic_filter=topic_filter)
    bm25_results = bm25_retriever(query, corpus_texts, bm25_index, top_k=5, topic_filter=topic_filter, corpus_metadata=corpus_metadata)

    all_docs = {doc.page_content: 0 for doc in dense_results + bm25_results}
    for rank, doc in enumerate(dense_results):
        all_docs[doc.page_content] += 1 / (60 + rank)
    for rank, doc in enumerate(bm25_results):
        all_docs[doc.page_content] += 1 / (60 + rank)

    ranked = sorted(all_docs.items(), key=lambda x: x[1], reverse=True)
    top_docs = [Document(page_content=d, metadata={"score": float(s)}) for d, s in ranked[:3]]
    return top_docs


def combine_chunks(inputs):
    """
    Combine top-1 chunk from each retriever (crossencode, bm25, rankfusion)
    with deduplication by source + page.
    """
    # Helper: safely get top-1 document
    def get_top1(key):
        docs = inputs.get(key, [])
        return docs[0] if docs else None

    # Get top-1 from each
    cross_doc = get_top1("crossencode")
    bm25_doc = get_top1("bm25")
    rank_doc = get_top1("rankfusion")

    # Deduplicate by source + page
    seen = set()
    chunks = []

    for doc in [cross_doc, bm25_doc, rank_doc]:
        if doc is None:
            continue

        # Create unique key: source filename + page number
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "0")
        unique_key = f"{source}:{page}"

        if unique_key not in seen:
            seen.add(unique_key)
            chunks.append(doc.page_content.strip())

    # Join with double newline
    return "\n\n".join(chunks).strip()

combine_runnable = RunnableLambda(combine_chunks)

# -----------------------------
# ⚡ Parallel Retrieval Runner
# -----------------------------
async def parallel_retrieval(x):
    topic_filter = x.get("topic_filter")
    corpus_metadata = x.get("corpus_metadata")

    cross_task = asyncio.create_task(crossencoder_retriever(x["query"], x["chroma_db"], topic_filter))
    rank_task = asyncio.create_task(rankfusion_retriever(x["query"], x["chroma_db"], x["corpus_texts"], x["bm25_index"], topic_filter, corpus_metadata))

    bm25 = bm25_retriever(x["query"], x["corpus_texts"], x["bm25_index"], topic_filter=topic_filter, corpus_metadata=corpus_metadata)
    crossencode, rankfusion = await asyncio.gather(cross_task, rank_task)

    return {
        "crossencode": crossencode,
        "bm25": bm25,
        "rankfusion": rankfusion,
        "query": x["query"]
    }

parallel_runnable = RunnableLambda(parallel_retrieval)