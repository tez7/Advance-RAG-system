from langchain_text_splitters import RecursiveCharacterTextSplitter
import pickle


# def chunk_documents(docs, chunk_size, chunk_overlap):
#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=chunk_size,
#         chunk_overlap=chunk_overlap,
#         length_function=len,
#         separators=["\n\n", "\n", " ", ""]
#     )
    
#     print(f"Chunking {len(docs)} documents...")
#     chunks = text_splitter.split_documents(docs)
#     print(f"Created {len(chunks)} chunks.")
    
#     return chunks

# if __name__ == "__main__":
#     # Load documents from disk
#     try:
#         with open("documents.pkl", "rb") as f:
#             docs, sources = pickle.load(f)
#     except FileNotFoundError:
#         print("Error: documents.pkl not found. Please run data_ingestion.py first.")
#         exit(1)
    
#     print(f"\nReceived {len(docs)} documents from data_ingestion.py")
#     print(f"From {len(sources)} unique PDF files")
    
#     # Chunk the documents
#     chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=200)
    
#     # Print statistics
#     print(f"\n{'='*50}")
#     print(f"Total chunks created: {len(chunks)}")
#     if chunks:
#         print(f"Average chunk size: {sum(len(c.page_content) for c in chunks) / len(chunks):.0f} characters")
#         print(f"\nSample chunk (first 200 chars):")
#         print(f"{chunks[0].page_content[:200]}...")
#         print(f"\nChunk metadata: {chunks[0].metadata}")
#     else:
#         print("No chunks created.")


#================

# chunk.py
# from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List

def chunk_documents(docs: List, chunk_size: int = 1000, chunk_overlap: int = 200) -> List:
    """
    Split Document objects into smaller chunks while preserving and propagating metadata.
    Each chunk will keep metadata like 'source' and 'topic' (inherited from original doc).
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    print(f"Chunking {len(docs)} documents...")
    chunks = text_splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    # Ensure chunk metadata includes source and topic (inherited from original documents)
    for chunk in chunks:
        # Some splitters preserve metadata; ensure keys exist and are normalized
        src = chunk.metadata.get("source") or chunk.metadata.get("filename") or "unknown.pdf"
        topic = chunk.metadata.get("topic") or "general"
        chunk.metadata = {**chunk.metadata, "source": src, "topic": topic}

    return chunks

if __name__ == "__main__":
    # Load documents from disk
    try:
        with open("documents.pkl", "rb") as f:
            docs, sources = pickle.load(f)
    except FileNotFoundError:
        print("Error: documents.pkl not found. Please run data_ingestion.py first.")
        exit(1)
    
    print(f"\nReceived {len(docs)} documents from data_ingestion.py")
    print(f"From {len(sources)} unique PDF files")
    
    # Chunk the documents
    chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=200)
    
    # Print statistics
    print(f"\n{'='*50}")
    print(f"Total chunks created: {len(chunks)}")
    if chunks:
        print(f"Average chunk size: {sum(len(c.page_content) for c in chunks) / len(chunks):.0f} characters")
        print(f"\nSample chunk (first 200 chars):")
        print(f"{chunks[0].page_content[:200]}...")
        print(f"\nChunk metadata: {chunks[0].metadata}")
    else:
        print("No chunks created.")