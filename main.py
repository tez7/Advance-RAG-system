from data_ingestion import load_data
from chunking import chunk_documents
from retrieval import parallel_runnable, combine_runnable
from langchain_core.runnables import RunnableLambda
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from rank_bm25 import BM25Okapi
import os
import asyncio
from prompt import build_conversation_prompt
from utils import load_env, init_model
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from intent_classifier import detect_manual_intent_score, classify_intent_llm, combine_intents
from response_generator import generate_generic_response, generate_task_response
from classify_topic import classify_topic
from collections import defaultdict
import json
import pickle
from typing import List, Tuple, Dict, Any
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity



# async def main():

#     # Step 0: Load environment + model
#     groq_api_key = load_env()
#     model = init_model(groq_api_key)

#     # Step 1: Load data
#     directory = "/Users/tejanand/Desktop/rag/datafolder"
#     docs, sources = load_data(directory)
    
#     print(f"\nLoaded {len(docs)} unique document pages.")
#     print(f"From {len(sources)} unique PDF files:")
#     for source in sorted(list(sources)):
#         print(f" - {os.path.basename(source)}")
    
#     # Step 2: Chunk documents
#     chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=200)
    
#     print(f"\n{'='*50}")
#     print(f"Total chunks created: {len(chunks)}")
#     if chunks:
#         print(f"Average chunk size: {sum(len(c.page_content) for c in chunks) / len(chunks):.0f} characters")
#         print(f"\nSample chunk (first 100 chars):")
#         print(f"{chunks[0].page_content[:100]}...")
#         print(f"\nChunk metadata: {chunks[0].metadata}")
#     else:
#         print("No chunks created.")
#         return

#     # Step 3: Initialize Chroma database
#     embedding_function = SentenceTransformerEmbeddings(model_name='all-MiniLM-L6-v2')
#     persist_directory = "./chroma_db"
    
#     print(f"\nInitializing Chroma database at {persist_directory}...")
#     chroma_db = Chroma(
#         collection_name="rag_docs",
#         embedding_function=embedding_function,
#         persist_directory=persist_directory
#     )
    
#     # Check if collection is empty, and add chunks if needed
#     if not chroma_db.get()['documents']:
#         print(f"Adding {len(chunks)} chunks to Chroma database...")
#         chroma_db.add_documents(chunks)
#         print("Chunks added to database.")
#     else:
#         print("Chroma database already contains documents. Skipping addition.")

#     # Step 4: Initialize BM25 index
#     print("\nInitializing BM25 index...")
#     corpus_texts = [doc.page_content for doc in chunks]
#     tokenized_corpus = [doc.lower().split() for doc in corpus_texts]
#     bm25_index = BM25Okapi(tokenized_corpus)
#     print("BM25 index created.")

#     # Step 5: Start Chatbot Loop
#     print("\n🤖 Chatbot is ready! Type 'exit' or 'quit' to end the chat.\n")
#     while True:
#         query = input("\n🧠 Enter your question: ").strip()

#         # Exit condition
#         if query.lower() in ["exit", "quit", "bye", "goodbye", "see you", "stop", "end"]:
#             print("\n🤖 Assistant: Goodbye! 👋")
#             break
    
#         # step 5: Intent Detection (Intent classification (manual + LLM))
#         #=============initial version=============
#         # manual_intent = detect_manual_intent(query)
#         # llm_intent = await classify_intent_llm(query, model)
#         # final_intent = combine_intents(manual_intent, llm_intent)
    
#         # print(f"\n[Manual Intent]: {manual_intent}")
#         # print(f"[LLM Intent]: {llm_intent}")
#         # print(f"[Final Intent]: {final_intent}")
#         #==========================================

#         #===========threshold version==========
#         # Manual intent scoring
#         # manual_intent = detect_manual_intent_score(query)
#         # print(f"[Manual Intent Detected]: {manual_intent}")

#         # # LLM-based intent classification
#         # llm_intent = await classify_intent_llm(query, model)
#         # print(f"[LLM Intent Detected]: {llm_intent}")

#         # # Combine both
#         # final_intent = combine_intents(manual_intent, llm_intent, threshold=0.5)
#         # print(f"[Final Intent]: {final_intent}")
#         #===================================================

#         #===========threshold + label version================
#         manual_score, manual_label = detect_manual_intent_score(query)
#         print(f"[Manual Intent Score]: {manual_score:.2f}, {manual_label}")

#         # LLM-based intent classification
#         llm_intent = await classify_intent_llm(query, model)
#         print(f"[LLM Intent Detected]: {llm_intent}")

#         # Combine both using threshold
#         final_intent = combine_intents(manual_score, llm_intent, threshold=0.5)
#         print(f"[Final Intent]: {final_intent}")
#         #==================================================

#         # Step 6: Route based on intent(Handle Query)
#         if final_intent == "generic":
#             # Skip retrieval
#             response = await generate_generic_response(query, model)

# #==============no use of generate_task_response from response_generator.py bcoz all thing define manually here=============
#         # else:
#             # Run retrieval pipeline
#             # inputs = {"query": query, "chroma_db": chroma_db, "corpus_texts": corpus_texts, "bm25_index": bm25_index}
#             # retrieval_result = await parallel_runnable.ainvoke(inputs)
#             # final_result = combine_runnable.invoke(retrieval_result)

#             # --- Print top 3 from each retriever ---
#             # print("\n🔍 TOP 3 RETRIEVALS\n")

#             # def print_top_docs(name, docs):
#             #     print(f"--- {name} ---")
#             #     for i, doc in enumerate(docs[:3]):
#             #         print(f"{i+1}. {doc.page_content[:100]}...\n")

#             # print_top_docs("CrossEncoder", retrieval_result['crossencode'])
#             # print_top_docs("BM25", retrieval_result['bm25'])
#             # print_top_docs("RankFusion", retrieval_result['rankfusion'])

#             # Generate final answer using RAG context
#             # conversation = build_conversation_prompt(query, final_result)
#             # response = model.invoke(conversation).content
# #========================================================================================

# #================use of generate_task_response from response_generator.py bcoz all things define there atgenerate_task_response=============
#         else:
#             # Run retrieval pipeline
#             inputs = {"query": query, "chroma_db": chroma_db, "corpus_texts": corpus_texts, "bm25_index": bm25_index}
#             retrieval_result = await parallel_runnable.ainvoke(inputs)
            
#             # --- Print top 3 from each retriever ---
#             print("\n🔍 TOP 3 RETRIEVALS\n")

#             def print_top_docs(name, docs):
#                 print(f"--- {name} ---")
#                 for i, doc in enumerate(docs[:3]):
#                     print(f"{i+1}. {doc.page_content[:100]}...\n")

#             print_top_docs("CrossEncoder", retrieval_result['crossencode'])
#             print_top_docs("BM25", retrieval_result['bm25'])
#             print_top_docs("RankFusion", retrieval_result['rankfusion'])     
            
#             response = await generate_task_response(query, retrieval_result, model)

#         print(f"\n🤖 Assistant: {response}\n")


# if __name__ == "__main__":
#     asyncio.run(main())

# #     # Run parallel retrieval
# #     retrieval_result = await parallel_runnable.ainvoke(inputs)

# #     # ===========================
# #     # 🧾 DISPLAY OUTPUT CLEARLY
# #     # ===========================

# #     print(f"\n{'='*70}")
# #     print("🔍 TOP RETRIEVALS\n")

# #     print("1️⃣ CrossEncoder Top Chunk:\n")
# #     print(retrieval_result['crossencode'][0].page_content[:500] if retrieval_result['crossencode'] else "None found", "\n")

# #     print("2️⃣ BM25 Top Chunk:\n")
# #     print(retrieval_result['bm25'][0].page_content[:500] if retrieval_result['bm25'] else "None found", "\n")

# #     print("3️⃣ RankFusion Top Chunk:\n")
# #     print(retrieval_result['rankfusion'][0].page_content[:500] if retrieval_result['rankfusion'] else "None found", "\n")
    
# #     # Combine results
# #     final_result = combine_runnable.invoke(retrieval_result)

# #     conversation = build_conversation_prompt(query, final_result)

# #     response = model.invoke(conversation)
    
# #     print(f"\n{'='*50}")
# #     print("Final combined result:")
# #     print(final_result)
# #     print(f"{'='*70}\n")

# # if __name__ == "__main__":
# #     asyncio.run(main())


#===============new============



# -------------------------------
# 🚀 MAIN CHATBOT LOOP
# -------------------------------
# async def main():
#     # Step 0: Initialize Model
#     groq_api_key = load_env()
#     model = init_model(groq_api_key)

#     # Step 1: Load and prepare data
#     directory = "/Users/tejanand/Desktop/rag/datafolder"
#     docs, sources = load_data(directory)

#     for doc in docs:
#         # Ensure 'source' and 'topic' metadata
#         source = doc.metadata.get("source", "unknown.pdf")
#         if not doc.metadata.get("topic"):
#             doc.metadata["topic"] = classify_topic(source)

#     # Debug log for topic distribution
#     topic_counts = {}
#     for d in docs:
#         topic_counts[d.metadata["topic"]] = topic_counts.get(d.metadata["topic"], 0) + 1
#     print(f"[DEBUG] Topic distribution: {topic_counts}")

#     print(f"\nLoaded {len(docs)} document pages from {len(sources)} PDF files:")
#     for s in sorted(list(sources)):
#         print(f" - {os.path.basename(s)}")

#     # Step 2: Chunking
#     chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=200)
#     print(f"\nTotal chunks created: {len(chunks)}")
#     if chunks:
#         print(f"Avg chunk size: {sum(len(c.page_content) for c in chunks)/len(chunks):.0f}")
#         print(f"Sample metadata: {chunks[0].metadata}")
#     else:
#         print("No chunks created, exiting.")
#         return

#     # Step 3: Persistent Chroma DB
#     embedding_function = SentenceTransformerEmbeddings(model_name='all-MiniLM-L6-v2')
#     persist_directory = "./chroma_db"

#     print(f"\nInitializing Chroma at {persist_directory}...")
#     chroma_db = Chroma(
#         collection_name="rag_docs",
#         embedding_function=embedding_function,
#         persist_directory=persist_directory
#     )

#     # Only add if empty
#     if not chroma_db.get()["documents"]:
#         print("Adding chunks to Chroma...")
#         chroma_db.add_documents(chunks)
#         print("Chunks added.")
#     else:
#         print("Chroma already contains documents — skipping add.")

#     # Step 4: Build BM25 indices per topic
#     # print("\nBuilding BM25 indices per topic...")
#     # topic_to_texts = defaultdict(list)
#     # topic_to_metadata = defaultdict(list)

#     # for doc in docs:
#     #     topic = doc.metadata.get("topic", "general")
#     #     topic_to_texts[topic].append(doc.page_content)
#     #     topic_to_metadata[topic].append(doc.metadata)

#     # bm25_indices = {}
#     # for topic, texts in topic_to_texts.items():
#     #     tokenized = [t.lower().split() for t in texts]
#     #     bm25_indices[topic] = BM25Okapi(tokenized)
#     # print(f"[DEBUG] Built BM25 indices for topics: {list(bm25_indices.keys())}")

#     # --- Build BM25 indices per topic using CHUNKS ---
#     print("\nBuilding BM25 indices per topic from CHUNKS...")
#     topic_to_texts = defaultdict(list)
#     topic_to_metadata = defaultdict(list)

#     for chunk in chunks:  # ← CHANGED: use chunks, not docs
#         topic = chunk.metadata.get("topic", "general")
#         topic_to_texts[topic].append(chunk.page_content)
#         topic_to_metadata[topic].append(chunk.metadata)

#     bm25_indices = {}
#     for topic, texts in topic_to_texts.items():
#         if texts:  # avoid empty
#             tokenized = [t.lower().split() for t in texts]
#             bm25_indices[topic] = BM25Okapi(tokenized)
#         else:
#             print(f"[BM25] No chunks for topic: {topic}")
#     print(f"[DEBUG] Built BM25 indices for topics: {list(bm25_indices.keys())}")

#     # Step 5: Start chatbot
#     print("\n🤖 Chatbot ready! Type 'exit', 'quit', 'bye', etc. to stop.\n")

#     while True:
#         query = input("\n🧠 Enter your question: ").strip()
#         if query.lower() in ["exit", "quit", "bye", "goodbye", "see you", "stop", "end"]:
#             print("\n👋 Goodbye!")
#             break

#         # --- Intent Classification ---
#         manual_score, manual_label = detect_manual_intent_score(query)
#         print(f"[Manual Intent Score]: {manual_score:.2f}, {manual_label}")

#         llm_intent = await classify_intent_llm(query, model)
#         print(f"[LLM Intent Detected]: {llm_intent}")

#         final_intent = combine_intents(manual_score, llm_intent, threshold=0.5)
#         print(f"[Final Intent]: {final_intent}")

#         if final_intent == "generic":
#             response = await generate_generic_response(query, model)
#         else:
#             # --- Topic-based Retrieval ---
#             topic_filter = classify_topic(query)
#             print(f"[Metadata Filter Topic]: {topic_filter or 'None'}")

#             # Retrieve correct BM25 index + corpus for that topic
#             bm25_index = bm25_indices.get(topic_filter)
#             corpus_texts = topic_to_texts.get(topic_filter, [])
#             corpus_metadata = topic_to_metadata.get(topic_filter, [])

#             if not bm25_index:
#                 print(f"[BM25] ⚠️ No index for '{topic_filter}', using fallback 'general'.")
#                 bm25_index = bm25_indices.get("general")
#                 corpus_texts = topic_to_texts.get("general", [])
#                 corpus_metadata = topic_to_metadata.get("general", [])

#             # Inputs to parallel retrieval
#             inputs = {
#                 "query": query,
#                 "chroma_db": chroma_db,
#                 "bm25_index": bm25_index,
#                 "corpus_texts": corpus_texts,
#                 "corpus_metadata": corpus_metadata,
#                 "topic_filter": topic_filter,
#             }

#             retrieval_result = await parallel_runnable.ainvoke(inputs)

#             # --- Display top retrieval results ---
#             print("\n🔍 TOP 3 RETRIEVAL RESULTS\n")
#             for name in ["crossencode", "bm25", "rankfusion"]:
#                 if name in retrieval_result:
#                     print(f"--- {name.upper()} ---")
#                     for i, doc in enumerate(retrieval_result[name][:3]):
#                         src = doc.metadata.get('source', 'unknown')
#                         conf = doc.metadata.get('confidence', 'N/A')
#                         print(f"{i+1}. [{src}] (score={conf}) {doc.page_content[:100]}...\n")

#             # Generate final LLM response
#             response = await generate_task_response(query, retrieval_result, model)

#         print(f"\n🤖 Assistant: {response}\n")


# if __name__ == "__main__":
#     asyncio.run(main())


# ---- Cache files ---------------------------------------------------------
BM25_CACHE_FILE = "bm25_indices.pkl"
RESPONSE_CACHE_FILE = "response_cache.json"
EMBEDDING_CACHE_FILE = "query_embeddings.pkl"  # ← NEW
MAX_CACHE_SIZE = 10_000
SEMANTIC_THRESHOLD = 0.7  # 95% similarity = hit

# ---- Load BM25 cache -----------------------------------------------------
bm25_indices: Dict = {}
if os.path.exists(BM25_CACHE_FILE):
    try:
        with open(BM25_CACHE_FILE, "rb") as f:
            bm25_indices = pickle.load(f)
        print(f"[BM25] Loaded cached indices for {len(bm25_indices)} topics.")
    except Exception as e:
        print(f"[BM25] Failed to load cache ({e}); will rebuild.")
else:
    print("[BM25] No cache file found – will build indices.")

# ---- Load response cache -------------------------------------------------
response_cache: Dict[str, str] = {}
if os.path.exists(RESPONSE_CACHE_FILE):
    try:
        with open(RESPONSE_CACHE_FILE, "r", encoding="utf-8") as f:
            response_cache = json.load(f)
        print(f"[CACHE] Loaded {len(response_cache)} cached responses.")
    except Exception as e:
        print(f"[CACHE] Failed to load response cache ({e}); starting fresh.")
else:
    print("[CACHE] No response cache file – will create one.")

# ---- Load query embeddings for semantic cache ----------------------------
query_embeddings: dict[str, List[float]] = {}
if os.path.exists(EMBEDDING_CACHE_FILE):
    try:
        with open(EMBEDDING_CACHE_FILE, "rb") as f:
            query_embeddings = pickle.load(f)
        print(f"[SEMANTIC CACHE] Loaded embeddings for {len(query_embeddings)} queries.")
    except Exception as e:
        print(f"[SEMANTIC CACHE] Failed to load embeddings ({e}); starting fresh.")
else:
    print("[SEMANTIC CACHE] No embedding cache – will build.")

# ---- Embedding function (for semantic cache) -----------------------------
embedding_function = SentenceTransformerEmbeddings(model_name='all-MiniLM-L6-v2')

# -------------------------------------------------------------------------
async def main():
    global bm25_indices, response_cache, query_embeddings

    # Step 0: Initialize Model
    groq_api_key = load_env()
    model = init_model(groq_api_key)

    # Step 1: Load and prepare data
    directory = "/Users/tejanand/Desktop/rag/datafolder"
    docs, sources = load_data(directory)

    topic_counts = {}
    for d in docs:
        topic_counts[d.metadata["topic"]] = topic_counts.get(d.metadata["topic"], 0) + 1
    print(f"[DEBUG] Topic distribution: {topic_counts}")

    print(f"\nLoaded {len(docs)} document pages from {len(sources)} PDF files:")
    for s in sorted(list(sources)):
        print(f" - {os.path.basename(s)}")

    # Step 2: Chunking
    chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=200)
    print(f"\nTotal chunks created: {len(chunks)}")
    if chunks:
        avg = sum(len(c.page_content) for c in chunks) / len(chunks)
        print(f"Avg chunk size: {avg:.0f}")
        print(f"Sample metadata: {chunks[0].metadata}")
    else:
        print("No chunks created, exiting.")
        return

    # Step 3: Persistent Chroma DB
    chroma_db = Chroma(
        collection_name="rag_docs",
        embedding_function=embedding_function,
        persist_directory="./chroma_db"
    )
    if not chroma_db.get()["documents"]:
        print("Adding chunks to Chroma...")
        chroma_db.add_documents(chunks)
        print("Chunks added.")
    else:
        print("Chroma already contains documents – skipping add.")

    # --------------------------------------------------------------
    # Step 4: Build BM25 indices per topic using CHUNKS (FIXED)
    # --------------------------------------------------------------
    topic_to_texts = defaultdict(list)
    topic_to_metadata = defaultdict(list)

    if not bm25_indices:
        print("\nBuilding BM25 indices per topic from CHUNKS...")
        for chunk in chunks:
            topic = chunk.metadata.get("topic", "general")
            topic_to_texts[topic].append(chunk.page_content)
            topic_to_metadata[topic].append(chunk.metadata)

        for topic, texts in topic_to_texts.items():
            if texts:
                tokenized = [t.lower().split() for t in texts]
                bm25_indices[topic] = BM25Okapi(tokenized)
            else:
                print(f"[BM25] No chunks for topic: {topic}")

        try:
            with open(BM25_CACHE_FILE, "wb") as f:
                pickle.dump(bm25_indices, f)
            print(f"[BM25] Cached indices to {BM25_CACHE_FILE}")
        except Exception as e:
            print(f"[BM25] Could not save cache: {e}")
    else:
        print(f"[BM25] Using cached indices for {len(bm25_indices)} topics.")
        for chunk in chunks:
            topic = chunk.metadata.get("topic", "general")
            topic_to_texts[topic].append(chunk.page_content)
            topic_to_metadata[topic].append(chunk.metadata)

    # Step 5: Chatbot loop
    print("\nChatbot ready! Type 'exit', 'quit', 'bye', etc. to stop.\n")

    while True:
        query = input("\nEnter your question: ").strip()
        if query.lower() in ["exit", "quit", "bye", "goodbye", "see you", "stop", "end"]:
            print("\nGoodbye!")
            break

        # ---- Normalize query for exact cache ------------------------------
        normalized_query = re.sub(r'\s+', ' ', query.strip().lower())

        # ---- 1. EXACT CACHE HIT -----------------------------------------
        if normalized_query in response_cache:
            response = response_cache[normalized_query]
            print(f"\n[EXACT CACHE HIT] '{normalized_query}'")
            print(f"Assistant: {response}\n")
            continue

        # ---- 2. SEMANTIC CACHE HIT --------------------------------------
        try:
            query_emb = np.array(embedding_function.embed_query(query)).reshape(1, -1)
            best_match = None
            best_sim = 0.0

            for cached_q, cached_emb in query_embeddings.items():
                cached_emb_array = np.array(cached_emb).reshape(1, -1)
                sim = cosine_similarity(query_emb, cached_emb_array)[0][0]
                if sim > best_sim and sim >= SEMANTIC_THRESHOLD:
                    best_sim = sim
                    best_match = cached_q

            if best_match:
                response = response_cache[best_match]
                print(f"\n[SEMANTIC CACHE HIT] Sim={best_sim:.3f} with: '{best_match}'")
                print(f"Assistant: {response}\n")
                # Still save normalized version for exact match
                response_cache[normalized_query] = response
                query_embeddings[normalized_query] = query_emb.flatten().tolist()
                continue
        except Exception as e:
            print(f"[SEMANTIC CACHE] Error during similarity: {e}")

        # ---- No cache hit → full RAG ------------------------------------
        print(f"[NO CACHE HIT] Running full RAG for: '{normalized_query}'")

        # ---- Intent classification ------------------------------------
        try:
            manual_score, manual_label = detect_manual_intent_score(query)
            print(f"[Manual Intent Score]: {manual_score:.2f}, {manual_label}")
            llm_intent = await classify_intent_llm(query, model)
            print(f"[LLM Intent Detected]: {llm_intent}")
            final_intent = combine_intents(manual_score, llm_intent, threshold=0.5)
            print(f"[Final Intent]: {final_intent}")
        except Exception as e:
            print(f"[ERROR] Intent failed: {e}")
            final_intent = "task"

        if final_intent == "generic":
            response = await generate_generic_response(query, model)
        else:
            topic_filter = classify_topic(query)
            print(f"[Metadata Filter Topic]: {topic_filter or 'None'}")

            bm25_index = bm25_indices.get(topic_filter)
            corpus_texts = topic_to_texts.get(topic_filter, [])
            corpus_metadata = topic_to_metadata.get(topic_filter, [])

            if not bm25_index:
                print(f"[BM25] Falling back to 'general'.")
                bm25_index = bm25_indices.get("general")
                corpus_texts = topic_to_texts.get("general", [])
                corpus_metadata = topic_to_metadata.get("general", [])

            inputs = {
                "query": query,
                "chroma_db": chroma_db,
                "bm25_index": bm25_index,
                "corpus_texts": corpus_texts,
                "corpus_metadata": corpus_metadata,
                "topic_filter": topic_filter,
            }

            try:
                retrieval_result = await parallel_runnable.ainvoke(inputs)
            except Exception as e:
                print(f"[ERROR] Retrieval failed: {e}")
                response = "Sorry, I couldn't process your question."
            else:
                response = await generate_task_response(query, retrieval_result, model)

        # ---- Save to cache (exact + semantic) -------------------------
        response_cache[normalized_query] = response
        query_embeddings[normalized_query] = query_emb.flatten().tolist()

        # Limit size
        if len(response_cache) > MAX_CACHE_SIZE:
            oldest = next(iter(response_cache))
            del response_cache[oldest]
            del query_embeddings[oldest]
            print(f"[CACHE] Evicted oldest entry.")

        # Save to disk
        try:
            with open(RESPONSE_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(response_cache, f, ensure_ascii=False, indent=2)
            with open(EMBEDDING_CACHE_FILE, "wb") as f:
                pickle.dump(query_embeddings, f)
        except Exception as e:
            print(f"[CACHE] Failed to save: {e}")

        print(f"\nAssistant: {response}\n")


if __name__ == "__main__":
    asyncio.run(main())