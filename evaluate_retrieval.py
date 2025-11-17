import os
import asyncio
import numpy as np
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity

from retrieval import dense_retriever, bm25_retriever, rankfusion_retriever
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from rank_bm25 import BM25Okapi
# from langchain.docstore.document import Document

from test_query import test_queries  # ← your small test set
from chunking import chunk_documents  # use your existing utils if available
from data_ingestion import load_data

# ---------- Evaluation Metrics ----------
def precision_recall_at_k(retrieved_texts, relevant_keywords, k=5):
    retrieved_at_k = retrieved_texts[:k]
    relevant_hits = 0

    for text in retrieved_at_k:
        if any(kw.lower() in text.lower() for kw in relevant_keywords):
            relevant_hits += 1

    precision = relevant_hits / len(retrieved_at_k) if retrieved_at_k else 0
    recall = relevant_hits / len(relevant_keywords) if relevant_keywords else 0
    return precision, recall


def mean_reciprocal_rank(retrieved_texts, relevant_keywords):
    for rank, text in enumerate(retrieved_texts, start=1):
        if any(kw.lower() in text.lower() for kw in relevant_keywords):
            return 1 / rank
    return 0


def ndcg_at_k(retrieved_texts, relevant_keywords, k=5):
    """Compute nDCG@k for a single query."""
    relevances = []
    for text in retrieved_texts[:k]:
        relevances.append(1 if any(kw.lower() in text.lower() for kw in relevant_keywords) else 0)

    if not any(relevances):
        return 0.0  # no relevant docs found

    dcg = sum(rel / np.log2(idx + 2) for idx, rel in enumerate(relevances))
    ideal_relevances = sorted(relevances, reverse=True)
    idcg = sum(rel / np.log2(idx + 2) for idx, rel in enumerate(ideal_relevances))

    return dcg / idcg if idcg > 0 else 0.0


# ---------- Evaluation Pipeline ----------
async def evaluate_retrieval():
    print("\n[STEP 1] Loading data...")
    directory = "/Users/tejanand/Desktop/rag/datafolder"
    docs, sources = load_data(directory)

    chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=200)
    print(f"Loaded {len(chunks)} chunks.")

    embedding_function = SentenceTransformerEmbeddings(model_name='all-MiniLM-L6-v2')
    chroma_db = Chroma(
        collection_name="rag_docs",
        embedding_function=embedding_function,
        persist_directory="./chroma_db"
    )

    # BM25 index build
    topic_to_texts = defaultdict(list)
    for c in chunks:
        topic = c.metadata.get("topic", "general")
        topic_to_texts[topic].append(c.page_content)

    bm25_index = BM25Okapi([t.lower().split() for t in topic_to_texts["general"]])
    corpus_texts = topic_to_texts["general"]

    # ---------- Evaluate Each Query ----------
    print("\n[STEP 2] Evaluating retrievers...\n")

    results = {"bm25": [], "dense": [], "rankfusion": []}

    for test in test_queries:
        query = test["query"]
        rel_kw = test["relevant_keywords"]
        print(f"Query: {query}")

        # Retrieve
        dense_docs = dense_retriever(query, chroma_db, top_k=5)
        bm25_docs = bm25_retriever(query, corpus_texts, bm25_index, top_k=5)
        rank_docs = await rankfusion_retriever(query, chroma_db, corpus_texts, bm25_index)

        dense_texts = [d.page_content for d in dense_docs]
        bm25_texts = [d.page_content for d in bm25_docs]
        rank_texts = [d.page_content for d in rank_docs]

        # Compute metrics
        for name, retrieved in zip(["bm25", "dense", "rankfusion"], [bm25_texts, dense_texts, rank_texts]):
            p, r = precision_recall_at_k(retrieved, rel_kw, k=5)
            mrr = mean_reciprocal_rank(retrieved, rel_kw)
            ndcg = ndcg_at_k(retrieved, rel_kw, k=5)
            results[name].append({"precision": p, "recall": r, "mrr": mrr, "ndcg": ndcg})
            print(f"  {name.upper()} → P@5={p:.2f}, R@5={r:.2f}, MRR={mrr:.2f}, nDCG@5={ndcg:.2f}")
        print("")

    # ---------- Averages ----------
    print("\n[STEP 3] Aggregating results...\n")
    for name, vals in results.items():
        if not vals:
            continue
        avg_p = np.mean([v["precision"] for v in vals])
        avg_r = np.mean([v["recall"] for v in vals])
        avg_m = np.mean([v["mrr"] for v in vals])
        avg_n = np.mean([v["ndcg"] for v in vals])
        print(f"{name.upper():10s} | P@5={avg_p:.3f} | R@5={avg_r:.3f} | MRR={avg_m:.3f} | nDCG@5={avg_n:.3f}")


if __name__ == "__main__":
    asyncio.run(evaluate_retrieval())
